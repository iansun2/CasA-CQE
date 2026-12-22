import numpy as np
import torch
import torch.nn as nn


class BaseBEVBackbone(nn.Module):
    def __init__(self, model_cfg,num_frames, input_channels):
        super().__init__()
        self.num_frames=num_frames
        self.model_cfg = model_cfg

        if self.model_cfg.get('LAYER_NUMS', None) is not None:
            assert len(self.model_cfg.LAYER_NUMS) == len(self.model_cfg.LAYER_STRIDES) == len(self.model_cfg.NUM_FILTERS)
            layer_nums = self.model_cfg.LAYER_NUMS
            layer_strides = self.model_cfg.LAYER_STRIDES
            num_filters = self.model_cfg.NUM_FILTERS
        else:
            layer_nums = layer_strides = num_filters = []

        if self.model_cfg.get('UPSAMPLE_STRIDES', None) is not None:
            assert len(self.model_cfg.UPSAMPLE_STRIDES) == len(self.model_cfg.NUM_UPSAMPLE_FILTERS)
            num_upsample_filters = self.model_cfg.NUM_UPSAMPLE_FILTERS
            upsample_strides = self.model_cfg.UPSAMPLE_STRIDES
        else:
            upsample_strides = num_upsample_filters = []

        num_levels = len(layer_nums)
        c_in_list = [input_channels, *num_filters[:-1]]
        self.blocks = nn.ModuleList()
        self.deblocks = nn.ModuleList()
        for idx in range(num_levels):
            cur_layers = [
                nn.ZeroPad2d(1),
                nn.Conv2d(
                    c_in_list[idx], num_filters[idx], kernel_size=3,
                    stride=layer_strides[idx], padding=0, bias=False
                ),
                nn.BatchNorm2d(num_filters[idx], eps=1e-3, momentum=0.01),
                nn.ReLU()
            ]
            for k in range(layer_nums[idx]):
                cur_layers.extend([
                    nn.Conv2d(num_filters[idx], num_filters[idx], kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(num_filters[idx], eps=1e-3, momentum=0.01),
                    nn.ReLU()
                ])
            self.blocks.append(nn.Sequential(*cur_layers))
            if len(upsample_strides) > 0:
                stride = upsample_strides[idx]
                if stride >= 1:
                    self.deblocks.append(nn.Sequential(
                        nn.ConvTranspose2d(
                            num_filters[idx], num_upsample_filters[idx],
                            upsample_strides[idx],
                            stride=upsample_strides[idx], bias=False
                        ),
                        nn.BatchNorm2d(num_upsample_filters[idx], eps=1e-3, momentum=0.01),
                        nn.ReLU()
                    ))
                else:
                    stride = np.round(1 / stride).astype(np.int)
                    self.deblocks.append(nn.Sequential(
                        nn.Conv2d(
                            num_filters[idx], num_upsample_filters[idx],
                            stride,
                            stride=stride, bias=False
                        ),
                        nn.BatchNorm2d(num_upsample_filters[idx], eps=1e-3, momentum=0.01),
                        nn.ReLU()
                    ))

        c_in = sum(num_upsample_filters)
        if len(upsample_strides) > num_levels:
            self.deblocks.append(nn.Sequential(
                nn.ConvTranspose2d(c_in, c_in, upsample_strides[-1], stride=upsample_strides[-1], bias=False),
                nn.BatchNorm2d(c_in, eps=1e-3, momentum=0.01),
                nn.ReLU(),
            ))

        #for child in self.children():
        #    for param in child.parameters():
        #        param.requires_grad = False

        self.num_bev_features = c_in

    def forward(self, data_dict):
        """
        Args:
            data_dict:
                spatial_features
        Returns:
        """
        for j in range(self.num_frames):
            if j==0:
                if 'temporal_features' in data_dict:
                    spatial_features = data_dict['temporal_features']
                else:
                    spatial_features = data_dict['spatial_features']
                ups = []
                x = spatial_features
                for i in range(len(self.blocks)):
                    x = self.blocks[i](x)

                    stride = int(spatial_features.shape[2] / x.shape[2])
                    if len(self.deblocks) > 0:
                        ups.append(self.deblocks[i](x))
                    else:
                        ups.append(x)

                if len(ups) > 1:
                    x = torch.cat(ups, dim=1)
                elif len(ups) == 1:
                    x = ups[0]

                if len(self.deblocks) > len(self.blocks):
                    x = self.deblocks[-1](x)

                data_dict['st_features_2d'] = x
            else:
                continue

        return data_dict


class SEBlock(nn.Module):
    """
    Squeeze Aggregated Excitation Network Block
    """
    def __init__(self, in_channels, reduction=4, num_branches=4):
        """
        Args:
            in_channels (int): 輸入特徵圖的通道數 C。
            reduction (int): 降維比例 r（預設 8），每個分支的輸出維度為 C//r。
            num_branches (int): 多分支數量（預設 4），控制聚合激勵的分支數。
        """
        super().__init__()
        self.in_channels = in_channels
        self.reduction = reduction
        self.num_branches = num_branches
        
        # Squeeze：全局平均池化
        self.pool = nn.AdaptiveAvgPool2d(1)
        
        # Aggregated Excitation：多分支 FC 層
        self.branches = nn.ModuleList([
            nn.Linear(in_channels, in_channels // reduction, bias=False)
            for _ in range(num_branches)
        ])
        
        # Excitation：將串聯特徵映射回原始通道數
        self.fc_excite = nn.Linear((in_channels // reduction) * num_branches, in_channels, bias=False)
        
        # 激活函數
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
        
        # 權重初始化
        for branch in self.branches:
            nn.init.kaiming_normal_(branch.weight, nonlinearity='relu')
        nn.init.kaiming_normal_(self.fc_excite.weight, nonlinearity='relu')

    def forward(self, x):
        # x: (B, C, H, W)
        b, c, _, _ = x.shape
        
        # Squeeze：全局平均池化
        y = self.pool(x).view(b, c)  # (B, C)
        
        # Aggregated Excitation：多分支處理
        branch_outputs = [self.relu(branch(y)) for branch in self.branches]  # List of (B, C//r)
        y = torch.cat(branch_outputs, dim=1)  # (B, C//r * num_branches)
        
        # Excitation：映射回原始通道數並生成注意力權重
        y = self.fc_excite(y)  # (B, C)
        y = self.sigmoid(y).view(b, c, 1, 1)  # (B, C, 1, 1)
        
        # Scale：特徵重新校準
        return x * y.expand_as(x)  # (B, C, H, W)

#sae best SaEnet


class BaseBEVBackboneSE(BaseBEVBackbone):
    """CaSAE-BEV: BaseBEVBackbone with a Squeeze-Aggregated-Excitation block after every level."""
    def __init__(self, model_cfg, num_frames, input_channels):
        super().__init__(model_cfg, num_frames, input_channels)
        for i, n_filters in enumerate(self.model_cfg.NUM_FILTERS):
            self.blocks[i] = nn.Sequential(*self.blocks[i].children(), SEBlock(n_filters))
