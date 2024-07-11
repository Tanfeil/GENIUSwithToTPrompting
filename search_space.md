# Search Space 

## Given Search Space 

### Model Architecture
- 1 - 3 convolution block
  - 2 layers per block with:
    - Conv2d
      - kernel_sizes: 3, 5, 7, 9 
    - BatchNorm2d 
      - true/false 
    - ReLU
- AdaptiveAvgPool2d
  - true/false
- 1 - 3 fully connected layers
  - FC
    - 8 - 256 hidden units 
  - ReLU 
  - Dropout 
    - dropout_rate: 0.0 - 0.9 
- 1 final FC layer for the output without any activation function

### Hyperparameters
- batch_size: 16 - 1024
- optimizer: Adam, SGD, Adamw 
  - for Adam and Adamw: 
    - beta1: 0.5 - 0.9999
    - beta2: 0.9 - 0.9999
    - adamsgrad: true/false
  - for SGD: 
    - momentum: 0.0 - 0.9999
    - nesterov: true/false 
- lr: 1e-5 - 1 
- use_wd: true/false
- weight_decay: 1e-8 - 0.1

## Our Search Space 
- I would simplify the search space by removing contraints and letting the model choose more freely 
- this way, the encoding of the search space will be simpler and will probably result in less errors from the model in generating the configuration 
- the model can then simply output JSON defining exactly the configuration

### Model Architecture
- conv_layer_channels: `List[int]` with at least 2 values defining the number of channels for each convolution layer
- conv_layer_kernel_sizes: `List[int]` with the same length as `conv_layer_channels` defining the kernel size for each convolution layer
- use_bn: bool 
- dropout_rate: float
- fc_layer_units: `List[int]` with at least 1 value defining the number of hidden units for each fully connected layer

### Hyperparameters
- batch_size: int
- optimizer: str
  - Adam
  - SGD
  - AdamW
- lr: float
- use_wd: bool
- weight_decay: float
- beta1: float (only for Adam and AdamW)
- beta2: float (only for Adam and AdamW)
- adamsgrad: bool (only for Adam and AdamW)
- momentum: float (only for SGD)
- nesterov: bool (only for SGD)
