import torch


class FireModuleSimpleByPass(torch.nn.Module):
    """
    Class representing the fire module explained and explored in the paper
    `SQUEEZENET: ALEXNET-LEVEL ACCURACY WITH 50X FEWER PARAMETERS AND <0.5MB MODEL SIZE`

    This class implements simple bypass residual connections as described in the paper where ever there is no change in filters in the output
    when compared to the input tensor.
    """

    def __init__(self,
                 in_channels: int,
                 s_1x1_channels: int,
                 e_1x1_channels: int,
                 e_3x3_channels: int,
                 projection: bool = False) -> None:
        """
        Method to instantiate :class: FireModuleSimpleByPass

        :param in_channels: Number of input channels for the squeeze layer.
        :param s_1x1_channels: Number of 1x1 channels present in the squeeze layer.
        :param e_1x1_channels: Number of 1x1 channels present in the expand layer.
        :param e_3x3_channels: Number of 3x3 channels present in the expand layer.
        :param projection: Boolean indicating whether residual connections are to be identity or projection residual connections. Defaults to False

        :returns: Instance of :class: FireModuleSimpleByPass
        """

        super().__init__()

        self.PROJECTION = projection

        self.squeeze_layer = torch.nn.Sequential(
                                torch.nn.Conv2d(in_channels=in_channels, out_channels=s_1x1_channels, kernel_size=1, stride=1, padding=0, dilation=1, bias=True),
                                torch.nn.ReLU())

        self.expand_1x1_layer = torch.nn.Sequential(
                                    torch.nn.Conv2d(in_channels=s_1x1_channels, out_channels=e_1x1_channels, kernel_size=1, stride=1, padding=0, dilation=1, bias=True))

        self.expand_3x3_layer = torch.nn.Sequential(
                                    torch.nn.Conv2d(in_channels=s_1x1_channels, out_channels=e_3x3_channels, kernel_size=3, stride=1, padding=1, dilation=1, bias=True))

        self.relu_layer = torch.nn.ReLU()

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        Method to perform forward propagation of input tensor through FireModuleComplexByPass

        :param X: input tensor

        :returns: Output of propagation operation performed on input tensor
        """

        squeezed_1x1 = self.squeeze_layer(X)
        expanded_1x1 = self.expand_1x1_layer(squeezed_1x1)
        expanded_3x3 = self.expand_3x3_layer(squeezed_1x1)

        expanded_combined = torch.concat([expanded_1x1, expanded_3x3], dim=1)

        if self.PROJECTION:
            return self.relu_layer(expanded_combined + X)

        return self.relu_layer(expanded_combined)


class FireModuleComplexByPass(torch.nn.Module):
    """
    Class representing the fire module explained and explored in the paper
    `SQUEEZENET: ALEXNET-LEVEL ACCURACY WITH 50X FEWER PARAMETERS AND <0.5MB MODEL SIZE`

    This class implements complex bypass residual connections as described in the paper where ever there is a change in filters in the output
    when compared to the input tensor.
    """

    def __init__(self,
                 in_channels: int,
                 s_1x1_channels: int,
                 e_1x1_channels: int,
                 e_3x3_channels: int,
                 projection: bool = False) -> None:
        """
        Method to instantiate :class: FireModuleComplexByPass

        :param in_channels: Number of input channels for the squeeze layer.
        :param s_1x1_channels: Number of 1x1 channels present in the squeeze layer.
        :param e_1x1_channels: Number of 1x1 channels present in the expand layer.
        :param e_3x3_channels: Number of 3x3 channels present in the expand layer.
        :param projection: Boolean indicating whether residual connections are to be identity or projection residual connections. Defaults to False

        :returns: Instance of :class: FireModuleComplexByPass
        """

        super().__init__()

        self.PROJECTION = projection

        self.squeeze_layer = torch.nn.Sequential(
                                torch.nn.Conv2d(in_channels=in_channels, out_channels=s_1x1_channels, kernel_size=1, stride=1, padding=0, dilation=1, bias=True),
                                torch.nn.ReLU())

        self.expand_1x1_layer = torch.nn.Sequential(
                                    torch.nn.Conv2d(in_channels=s_1x1_channels, out_channels=e_1x1_channels, kernel_size=1, stride=1, padding=0, dilation=1, bias=True))

        self.expand_3x3_layer = torch.nn.Sequential(
                                    torch.nn.Conv2d(in_channels=s_1x1_channels, out_channels=e_3x3_channels, kernel_size=3, stride=1, padding=1, dilation=1, bias=True))

        self.projection_layerr = torch.nn.Conv2d(in_channels=in_channels, out_channels=e_1x1_channels + e_3x3_channels, kernel_size=1, stride=1, padding=0, dilation=1, bias=True)

        self.relu_layer = torch.nn.ReLU()

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        Method to perform forward propagation of input tensor through FireModuleComplexByPass

        :param X: input tensor

        :returns: Output of propagation operation performed on input tensor
        """

        squeezed_1x1 = self.squeeze_layer(X)
        expanded_1x1 = self.expand_1x1_layer(squeezed_1x1)
        expanded_3x3 = self.expand_3x3_layer(squeezed_1x1)

        expanded_combined = torch.concat([expanded_1x1, expanded_3x3], dim=1)

        if self.PROJECTION:
            projected_input = self.projection_layerr(X)
    
            return self.relu_layer(expanded_combined + projected_input)

        return self.relu_layer(expanded_combined + X)


class SqueezeNetSimpleByPass(torch.nn.Module):
    """
    Class that represents implementation of SqueezeNet image classification model with simple bypass residual connections
    explained in the paper `SQUEEZENET: ALEXNET-LEVEL ACCURACY WITH 50X FEWER PARAMETERS AND <0.5MB MODEL SIZE`

    Note:
    We are not performing any compression of information in this model
    """

    def __init__(self, num_classes: int) -> None:
        """
        Method to instantiate :class: SqueezeNetSimpleByPass

        :param num_classes: Number of classes to train the model on

        :returns: Instance of :self: SqueezeNetSimpleByPass
        """

        super().__init__()

        # Input: (N, 3, 224, 224) -> Output: (N, 96, 111, 111)
        self.convolution_layer_1 = torch.nn.Sequential(
                                    torch.nn.Conv2d(in_channels=3, out_channels=96, kernel_size=7, stride=2, padding=2, dilation=1, bias=True),
                                    torch.nn.ReLU())
        # Input: (N, 96, 111, 111) -> Output: (N, 96, 55, 55)
        self.max_pooling_layer_1 = torch.nn.MaxPool2d(kernel_size=3, stride=2, padding=0, dilation=1)
        # Input: (N, 96, 55, 55) -> Output: (N, 128, 55, 55)
        self.fire_module_2 = FireModuleSimpleByPass(in_channels=96, s_1x1_channels=16, e_1x1_channels=64, e_3x3_channels=64, projection=False)
        # Input: (N, 128, 55, 55) -> Output: (N, 128, 55, 55)
        self.fire_module_3 = FireModuleSimpleByPass(in_channels=128, s_1x1_channels=16, e_1x1_channels=64, e_3x3_channels=64, projection=True)
        # Input: (N, 128, 55, 55) -> Output: (N, 256, 55, 55)
        self.fire_module_4 = FireModuleSimpleByPass(in_channels=128, s_1x1_channels=32, e_1x1_channels=128, e_3x3_channels=128, projection=False)
        # Input: (N, 256, 55, 55) -> Output: (N, 256, 27, 27)
        self.max_pooling_layer_2 = torch.nn.MaxPool2d(kernel_size=3, stride=2, padding=0, dilation=1)
        # Input: (N, 256, 27, 27) -> Output: (N, 256, 27, 27)
        self.fire_module_5 = FireModuleSimpleByPass(in_channels=256, s_1x1_channels=32, e_1x1_channels=128, e_3x3_channels=128, projection=True)
        # Input: (N, 256, 27, 27) -> Output: (N, 384, 27, 27)
        self.fire_module_6 = FireModuleSimpleByPass(in_channels=256, s_1x1_channels=48, e_1x1_channels=192, e_3x3_channels=192, projection=False)
        # Input: (N, 384, 27, 27) -> Output: (N, 384, 27, 27)
        self.fire_module_7 = FireModuleSimpleByPass(in_channels=384, s_1x1_channels=48, e_1x1_channels=192, e_3x3_channels=192, projection=True)
        # Input: (N, 384, 27, 27) -> Output: (N, 512, 27, 27)
        self.fire_module_8 = FireModuleSimpleByPass(in_channels=384, s_1x1_channels=64, e_1x1_channels=256, e_3x3_channels=256, projection=False)
        # Input: (N, 512, 27, 27) -> Output: (N, 512, 13, 13)
        self.max_pooling_layer_3 = torch.nn.MaxPool2d(kernel_size=3, stride=2, padding=0, dilation=1)
        # Input: (N, 512, 13, 13) -> Output: (N, 512, 13, 13)
        self.fire_module_9 = FireModuleSimpleByPass(in_channels=512, s_1x1_channels=64, e_1x1_channels=256, e_3x3_channels=256, projection=True)
        # Input: (N, 512, 13, 13) -> Output: (N, num_classes)
        self.convolution_layer_10 = torch.nn.Sequential(
                                        torch.nn.Dropout2d(p=0.5),
                                        torch.nn.Conv2d(in_channels=512, out_channels=num_classes, kernel_size=1, stride=1, padding=0, dilation=1, bias=False),
                                        torch.nn.ReLU(),
                                        torch.nn.AvgPool2d(kernel_size=13, stride=1, padding=0))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        Method to perform forward propagation of input tensor through SqueezeNet model.

        :param X: Input Tensor

        :returns: Output of SqueezeNet
        """

        X = self.convolution_layer_1(X)
        X = self.max_pooling_layer_1(X)
        X = self.fire_module_2(X)
        X = self.fire_module_3(X)
        X = self.fire_module_4(X)
        X = self.max_pooling_layer_2(X)
        X = self.fire_module_5(X)
        X = self.fire_module_6(X)
        X = self.fire_module_7(X)
        X = self.fire_module_8(X)
        X = self.max_pooling_layer_3(X)
        X = self.fire_module_9(X)

        return self.convolution_layer_10(X)


class SqueezeNetComplexByPass(torch.nn.Module):
    """
    Class that represents implementation of SqueezeNet image classification model with complex bypass residual connections
    explained in the paper `SQUEEZENET: ALEXNET-LEVEL ACCURACY WITH 50X FEWER PARAMETERS AND <0.5MB MODEL SIZE`

    Note:
    We are not performing any compression of information in this model
    """

    def __init__(self, num_classes: int) -> None:
        """
        Method to instantiate :class: SqueezeNetComplexByPass

        :param num_classes: Number of classes to train the model on

        :returns: Instance of :self: SqueezeNetComplexByPass
        """

        super().__init__()

        # Input: (N, 3, 224, 224) -> Output: (N, 96, 111, 111)
        self.convolution_layer_1 = torch.nn.Sequential(
                                    torch.nn.Conv2d(in_channels=3, out_channels=96, kernel_size=7, stride=2, padding=2, dilation=1, bias=True),
                                    torch.nn.ReLU())
        # Input: (N, 96, 111, 111) -> Output: (N, 96, 55, 55)
        self.max_pooling_layer_1 = torch.nn.MaxPool2d(kernel_size=3, stride=2, padding=0, dilation=1)
        # Input: (N, 96, 55, 55) -> Output: (N, 128, 55, 55)
        self.fire_module_2 = FireModuleComplexByPass(in_channels=96, s_1x1_channels=16, e_1x1_channels=64, e_3x3_channels=64, projection=True)
        # Input: (N, 128, 55, 55) -> Output: (N, 128, 55, 55)
        self.fire_module_3 = FireModuleComplexByPass(in_channels=128, s_1x1_channels=16, e_1x1_channels=64, e_3x3_channels=64, projection=False)
        # Input: (N, 128, 55, 55) -> Output: (N, 256, 55, 55)
        self.fire_module_4 = FireModuleComplexByPass(in_channels=128, s_1x1_channels=32, e_1x1_channels=128, e_3x3_channels=128, projection=True)
        # Input: (N, 256, 55, 55) -> Output: (N, 256, 27, 27)
        self.max_pooling_layer_2 = torch.nn.MaxPool2d(kernel_size=3, stride=2, padding=0, dilation=1)
        # Input: (N, 256, 27, 27) -> Output: (N, 256, 27, 27)
        self.fire_module_5 = FireModuleComplexByPass(in_channels=256, s_1x1_channels=32, e_1x1_channels=128, e_3x3_channels=128, projection=False)
        # Input: (N, 256, 27, 27) -> Output: (N, 384, 27, 27)
        self.fire_module_6 = FireModuleComplexByPass(in_channels=256, s_1x1_channels=48, e_1x1_channels=192, e_3x3_channels=192, projection=True)
        # Input: (N, 384, 27, 27) -> Output: (N, 384, 27, 27)
        self.fire_module_7 = FireModuleComplexByPass(in_channels=384, s_1x1_channels=48, e_1x1_channels=192, e_3x3_channels=192, projection=False)
        # Input: (N, 384, 27, 27) -> Output: (N, 512, 27, 27)
        self.fire_module_8 = FireModuleComplexByPass(in_channels=384, s_1x1_channels=64, e_1x1_channels=256, e_3x3_channels=256, projection=True)
        # Input: (N, 512, 27, 27) -> Output: (N, 512, 13, 13)
        self.max_pooling_layer_3 = torch.nn.MaxPool2d(kernel_size=3, stride=2, padding=0, dilation=1)
        # Input: (N, 512, 13, 13) -> Output: (N, 512, 13, 13)
        self.fire_module_9 = FireModuleComplexByPass(in_channels=512, s_1x1_channels=64, e_1x1_channels=256, e_3x3_channels=256, projection=False)
        # Input: (N, 512, 13, 13) -> Output: (N, num_classes)
        self.convolution_layer_10 = torch.nn.Sequential(
                                        torch.nn.Dropout2d(p=0.5),
                                        torch.nn.Conv2d(in_channels=512, out_channels=num_classes, kernel_size=1, stride=1, padding=0, dilation=1, bias=True),
                                        torch.nn.ReLU(),
                                        torch.nn.AvgPool2d(kernel_size=13, stride=1, padding=0))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        Method to perform forward propagation of input tensor through SqueezeNet model.

        :param X: Input Tensor

        :returns: Output of SqueezeNet
        """

        X = self.convolution_layer_1(X)
        X = self.max_pooling_layer_1(X)
        X = self.fire_module_2(X)
        X = self.fire_module_3(X)
        X = self.fire_module_4(X)
        X = self.max_pooling_layer_2(X)
        X = self.fire_module_5(X)
        X = self.fire_module_6(X)
        X = self.fire_module_7(X)
        X = self.fire_module_8(X)
        X = self.max_pooling_layer_3(X)
        X = self.fire_module_9(X)

        return self.convolution_layer_10(X)


