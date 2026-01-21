import torch
import torch.nn as nn
import torch.nn.functional as F

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, channels // reduction_ratio),
            nn.ReLU(),
            nn.Linear(channels // reduction_ratio, channels),
        )

    def forward(self, x):
    # with profiler.record_function("Channel Attention: pooling"):
        h, w = x.shape[2:]
        avg_pool = F.avg_pool2d(x, (h, w), stride=(h, w))
        max_pool = F.max_pool2d(x, (h, w), stride=(h, w))
    # with profiler.record_function("Channel Attention:mlp"):
        channel_att = self.mlp(avg_pool) + self.mlp(max_pool)
    # with profiler.record_function("Channel Attention:sigmoid"):
        scale = F.sigmoid(channel_att).unsqueeze(2).unsqueeze(3).expand_as(x)
        return x * scale
    
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.activate = nn.Sigmoid()

    def forward(self, x):  # [B,C,H,W]
        # with profiler.record_function("Spatial Attention"):
        avg_out = torch.mean(x, dim=1, keepdim=True)  # [B,1,H,W]
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)  # [B,2,H,W]
        x = self.conv1(x)
        return self.activate(x)  # [B,1,H,W]
    
class CBAM(nn.Module):
    '''
    Convolutional Block Attention Module
    '''
    def __init__(self, channels, reduction_ratio=4, spatial=True):
        super(CBAM, self).__init__()
        self.channel_attn = ChannelAttention(channels, reduction_ratio)
        if spatial:
            self.spatial_attn = SpatialAttention(kernel_size=7)
        else:
            self.spatial_attn = None

    def forward(self, x):
        out = self.channel_attn(x)
        if self.spatial_attn:
            out = self.spatial_attn(out)
        return out
    

class CSLSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size, bias):
        super(CSLSTMCell, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.kernel_size = kernel_size
        self.bias = bias
        self.padding = tuple([k // 2 for k in kernel_size])

        self.conv = nn.Conv2d(
            in_channels=self.input_dim + self.hidden_dim,
            out_channels=4 * self.hidden_dim,  # 4 gates
            kernel_size=self.kernel_size,
            padding=self.padding,
            bias=self.bias,
        )

        self.ci = nn.Parameter(torch.randn(1, self.hidden_dim, 1, 1))
        self.cf = nn.Parameter(torch.randn(1, self.hidden_dim, 1, 1))
        self.co = nn.Parameter(torch.randn(1, self.hidden_dim, 1, 1))

    def forward(self, input_tensor, cur_state):
        # current hidden state and cell state
        h_cur, c_cur = cur_state  # [B, hidden_dim, H, W]
        combined = torch.cat([input_tensor, h_cur], dim=1)  # [B, hidden+input, H, W]

        combined_conv = self.conv(combined)  # [B, 4*hidden_dim, H, W]
        cc_i, cc_f, cc_o, cc_g = torch.split(combined_conv, self.hidden_dim, dim=1)

        i = F.sigmoid(cc_i + self.ci * c_cur)
        f = F.sigmoid(cc_f + self.cf * c_cur)
        g = F.tanh(cc_g)
        c_next = f * c_cur + i * g
        o = F.sigmoid(cc_o + self.co * c_next)
        h_next = o * F.tanh(c_next)

        return h_next, c_next

    def init_hidden(self, batch_size, field_size):
        height, width = field_size
        return (
            torch.zeros(
                batch_size,
                self.hidden_dim,
                height,
                width,
                device=self.conv.weight.device,
            ),
            torch.zeros(
                batch_size,
                self.hidden_dim,
                height,
                width,
                device=self.conv.weight.device,
            ),
        )
    

class DuoAttnForeNet(nn.Module):
    def __init__(
        self,
        input_dims,
        hidden_dim,
        kernel_size,
        num_layers,
        output_dim=1,
        batch_first=True,  # [B, time, C, H, W] or [time, B, C, H, W]
        bias=True,
        attention=None,
        return_all_layer=False,
    ):
        super(DuoAttnForeNet, self).__init__()

        hidden_dim, kernel_size = self._check_consistency(
            hidden_dim, kernel_size, num_layers
        )

        self.num_layers = num_layers
        self.batch_first = batch_first
        self.return_all_layer = return_all_layer

        input_dim_state, input_dim_meteo = input_dims
        self.encoder_conv = nn.Conv2d(in_channels=input_dim_state,
                                      out_channels=hidden_dim[-1],
                                      kernel_size=(3,3),
                                      padding=(1,1),)

        cell_list = []
        for i in range(self.num_layers):
            cur_input_dim = hidden_dim[i - 1]+input_dim_meteo if i == 0 else hidden_dim[i - 1]

            cell_list.append(
                CSLSTMCell(
                    input_dim=cur_input_dim,
                    hidden_dim=hidden_dim[i],
                    kernel_size=kernel_size[i],
                    bias=bias,
                )
            )

        if attention == "CS":
            self.attention = CBAM(hidden_dim[-1]+input_dim_meteo)
        elif attention == "SA":
            self.attention = SpatialAttention()
        elif attention == "CA":
            self.attention = CBAM(hidden_dim[-1]+input_dim_meteo, spatial=False)
        else:
            self.attention = None

        self.linear_conv = nn.Conv3d(in_channels=hidden_dim[-1],
                                     out_channels=output_dim,
                                     kernel_size=(1,3,3),
                                     stride=(1,1,1),
                                     padding=(0,1,1))

        self.cell_list = nn.ModuleList(cell_list)

    def forward(self, state_var, meteo_var, hidden_state=None):
        '''
        state_var: state variable of size B,C=1,H,W
        meteo-var: meteorology variable of size B,t=8,C,H,W
        '''
        # if not self.batch_first:
        #     input_tensor = input_tensor.permute(1, 0, 2, 3, 4)  # [B, time, C, H, W]

        B, _, _, H, W = meteo_var.size()
        if hidden_state is None:
            hidden_state = self._init_hidden(batch_size=B, field_size=(H, W))

        output_inner = []

        seq_len = meteo_var.size(1)  # time steps
        cur_layer_input = self.encoder_conv(state_var)

        for t in range(seq_len):
            for layer_idx in range(self.num_layers):
                if layer_idx == 0:
                    cur_layer_input = torch.concat((cur_layer_input, meteo_var[:,t,:,:,:]), dim=1)
                    if self.attention is not None:
                        attention_map = self.attention(cur_layer_input) # apply attention
                        cur_layer_input = cur_layer_input * attention_map
                    hidden_state[layer_idx] = self.cell_list[layer_idx](input_tensor=cur_layer_input,
                                                     cur_state=hidden_state[layer_idx])
                else:
                    hidden_state[layer_idx] = self.cell_list[layer_idx](input_tensor=hidden_state[layer_idx-1][0],
                                                     cur_state=hidden_state[layer_idx])

            cur_layer_input= hidden_state[-1][0]
            output_inner.append(cur_layer_input)

        # stack output of each time step as input of next layer
        outputs = torch.stack(output_inner, dim=2)  # [B,hidden_dim,t,H,W]
        outputs = self.linear_conv(outputs) # [B,C=1,t,H,W]
        outputs = outputs.permute(0, 2, 1, 3, 4) #[B,t,C=1,H,W]

        return outputs

    def _init_hidden(self, batch_size, field_size):
        init_states = []
        for i in range(self.num_layers):
            init_states.append(self.cell_list[i].init_hidden(batch_size, field_size))
        return init_states

    def _check_consistency(self, hidden_dim, kernel_size, num_layers):
        if isinstance(hidden_dim, int):
            hidden_dim = [hidden_dim] * num_layers
        elif isinstance(hidden_dim, list) or isinstance(hidden_dim, tuple):
            if len(hidden_dim) != num_layers:
                raise ValueError("`hidden_dim` length must be equal to `num_layers`")
        else:
            raise ValueError("`hidden_dim` must be int or tuple or list")

        if isinstance(kernel_size, tuple):
            kernel_size = [kernel_size] * num_layers
        elif isinstance(kernel_size, list) and all(
            isinstance(elem, tuple) for elem in kernel_size
        ):
            if len(kernel_size) != num_layers:
                raise ValueError("`kernel_size` length must be equal to `num_layers`")
        else:
            raise ValueError("`kernel_size` must be tuple or list of tuples")
        return hidden_dim, kernel_size
    

if __name__=='__main__':
    if False:
        state_var = torch.randn(2,1,10,12)
        meteo = torch.randn(2,8,3,10,12)

        model = ConvLSTM(input_dims=(1,3),
                        hidden_dim=32,
                        kernel_size=[(7, 7),(5, 5),(3, 3),],
                        num_layers=3,
                        attention=['CS',None,None],
                        output_act='sigmoid')

        output = model(state_var,meteo)
        print('size of output is', output.size())


