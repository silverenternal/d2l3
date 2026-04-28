# Rust + tch-rs MLP 实验报告

## 实验目的

本实验参考 d2l 中 `mlp-scratch` 和 `mlp-concise` 的思路，用 Rust 和 `tch-rs` 完成 MNIST 分类任务。实现方式和常见课程代码不同，但实验内容仍然是 MLP 分类实验。

实验主要比较四类内容：

1. 纯线性深度网络增加层数后的效果。
2. 加入 ReLU 后，隐藏层数量变化对 MLP 的影响。
3. 隐藏单元数变化对 MLP 的影响。
4. 不同激活函数，包括 ReLU、Sigmoid、Tanh、LeakyReLU 和 PReLU 的表现。

## 实验环境

| 项目 | 内容 |
| --- | --- |
| 语言 | Rust |
| 深度学习库 | tch-rs |
| 数据集 | MNIST |
| 优化器 | Adam |
| epoch | 2 |
| batch size | 256 |
| learning rate | 0.001 |
| 输入维度 | 784 |
| 输出类别 | 10 |

## 数据集说明

实验使用 MNIST 手写数字数据集。每张图片大小为 `28 x 28`，在模型中展开成长度为 784 的向量。训练集有 60000 张图片，测试集有 10000 张图片。

程序读取数据后输出的形状为：

```text
train_images=[60000, 784]
train_labels=[60000]
test_images=[10000, 784]
test_labels=[10000]
```

本项目使用 MNIST，是因为 `tch-rs` 自带 MNIST 加载函数，代码更直接。Fashion-MNIST 文件格式类似，但这里没有额外实现加载函数。

## 关键代码片段

### scratch 版本 forward 逻辑

从零实现版本没有使用 `nn::linear`，而是自己保存每层的权重和偏置。

```rust
impl ModuleT for ScratchMlp {
    fn forward_t(&self, xs: &Tensor, _train: bool) -> Tensor {
        let mut hidden = xs.shallow_clone();
        for idx in 0..self.weights.len() {
            hidden = hidden.matmul(&self.weights[idx]) + &self.biases[idx];

            if idx + 1 < self.weights.len() {
                hidden = match self.activation {
                    ScratchActivation::None => hidden,
                    ScratchActivation::Relu => hidden.relu(),
                };
            }
        }
        hidden
    }
}
```

其中 `ScratchActivation::None` 表示纯线性网络，层与层之间不加激活函数；`ScratchActivation::Relu` 表示普通 MLP。

### 线性深度网络

线性深度网络只改变线性层数量，不添加非线性函数。

```rust
fn linear_depth(vs: &nn::Path<'_>, linear_layers: usize, hidden_units: i64) -> Self {
    let dims = dims_for(linear_layers, hidden_units);
    Self::new(vs, &dims, ScratchActivation::None)
}
```

例如 3 层线性网络对应：

```text
784 -> 128 -> 128 -> 10
```

### 不同激活函数

简洁版本使用 `tch::nn::seq` 搭建 MLP，通过 `match` 切换激活函数。

```rust
seq = match activation {
    ActivationKind::Relu => seq.add_fn(|xs| xs.relu()),
    ActivationKind::Sigmoid => seq.add_fn(|xs| xs.sigmoid()),
    ActivationKind::Tanh => seq.add_fn(|xs| xs.tanh()),
    ActivationKind::LeakyRelu => seq.add_fn(|xs| xs.leaky_relu()),
    ActivationKind::PRelu => {
        let alpha = (vs / "prelu").var("alpha", &[1], nn::Init::Const(0.25));
        let alpha_for_forward = alpha.shallow_clone();
        prelu_alpha = Some(alpha);
        seq.add_fn(move |xs| prelu(xs, &alpha_for_forward))
    }
};
```

### PReLU 实现

PReLU 的公式为：

```text
PReLU(x) = x,      x > 0
           a * x,  x <= 0
```

代码中 `a` 对应 `alpha`，它是可学习参数。

```rust
pub fn prelu(xs: &Tensor, alpha: &Tensor) -> Tensor {
    xs.relu() - alpha * xs.neg().relu()
}
```

PReLU 的导数为：

```text
dPReLU/dx = 1, x > 0
            a, x <= 0
```

### 训练和准确率计算

训练时每个 batch 计算 loss，然后调用 `backward_step` 完成反向传播和参数更新。

```rust
let logits = model.forward_t(&images, true);
let loss = logits.cross_entropy_for_logits(&labels);

opt.backward_step(&loss);
```

每个 epoch 训练结束后，再用更新后的模型重新计算训练集 loss、训练准确率和测试准确率。准确率在无梯度模式下计算：

```rust
let _guard = tch::no_grad_guard();
let logits = model.forward_t(&images, false);
let accuracy = logits.accuracy_for_logits(&labels);
```

### PReLU 曲线 CSV

程序生成了 `prelu_function.csv` 和 `prelu_derivative.csv`，字段为 `x,y`。

```rust
pub fn prelu_value(x: f64, alpha: f64) -> f64 {
    if x > 0.0 { x } else { alpha * x }
}

pub fn prelu_derivative(x: f64, alpha: f64) -> f64 {
    if x > 0.0 { 1.0 } else { alpha }
}
```

## 实验一：线性深度网络增加层数

本实验使用纯线性网络，层与层之间没有激活函数。结果来自当前项目中的 `results.md`。

| 层数 | loss | 训练准确率 | 测试准确率 |
| ---: | ---: | ---: | ---: |
| 1 | 0.3803 | 89.90% | 90.44% |
| 2 | 0.2775 | 92.24% | 92.01% |
| 3 | 0.2821 | 91.82% | 91.53% |
| 5 | 0.2958 | 91.64% | 91.38% |

从结果看，增加线性层数并没有持续提高测试准确率。原因是多个线性变换复合后仍然等价于一个线性变换：

```text
y = W3(W2(W1x + b1) + b2) + b3
```

最终仍可以写成：

```text
y = Wx + b
```

因此，没有非线性激活函数时，网络层数增加不代表表达能力真正增强。

## 实验二：MLP 增加隐藏层数量

本实验固定每个隐藏层宽度为 256，激活函数使用 ReLU，只改变隐藏层数量。

网络结构大致为：

```text
784 -> 256 -> 10
784 -> 256 -> 256 -> 10
784 -> 256 -> 256 -> 256 -> 10
```

实验结果如下：

| 隐藏层数量 | loss | 训练准确率 | 测试准确率 |
| ---: | ---: | ---: | ---: |
| 1 | 0.1266 | 96.50% | 96.04% |
| 2 | 0.0761 | 97.81% | 96.85% |
| 3 | 0.0674 | 98.07% | 97.29% |
| 5 | 0.0691 | 97.88% | 96.84% |

从结果看，1 个隐藏层到 3 个隐藏层时，测试准确率从 96.04% 提高到 97.29%。这说明在加入 ReLU 后，增加隐藏层数量确实能提高模型表达能力。

但是 5 个隐藏层的测试准确率为 96.84%，没有继续超过 3 个隐藏层。可能原因是层数增加后参数更多，训练也更难；本实验只训练 2 个 epoch，更深的网络不一定能在同样训练设置下达到最好效果。

## 实验三：改变隐藏层单元数量

本实验使用 scratch MLP，固定一层隐藏层，激活函数为 ReLU，只改变隐藏单元数量。

| 隐藏单元数 | loss | 训练准确率 | 测试准确率 |
| ---: | ---: | ---: | ---: |
| 64 | 0.1957 | 94.52% | 94.20% |
| 128 | 0.1712 | 95.21% | 95.05% |
| 256 | 0.1302 | 96.33% | 96.10% |
| 512 | 0.1012 | 97.19% | 96.56% |

可以看到，隐藏单元数从 64 增加到 512 后，测试准确率从 94.20% 提高到 96.56%。这说明隐藏单元数增加后，模型容量变大，可以拟合更复杂的分类边界。

不过隐藏单元数变大也会增加参数量和训练时间。如果训练更多 epoch 或数据量较少，过大的模型也可能出现过拟合。

## 实验四：不同激活函数对比

本实验使用 `tch::nn::seq` 构建 MLP，结构固定为：

```text
784 -> 256 -> 10
```

不同激活函数的结果如下：

| 激活函数 | loss | 训练准确率 | 测试准确率 | 备注 |
| --- | ---: | ---: | ---: | --- |
| ReLU | 0.1281 | 96.51% | 96.18% |  |
| Sigmoid | 0.2769 | 92.16% | 92.20% |  |
| Tanh | 0.1807 | 94.86% | 94.63% |  |
| LeakyReLU | 0.1331 | 96.17% | 95.79% |  |
| PReLU | 0.1314 | 96.33% | 95.88% | alpha=-0.0272 |

本次实验中 ReLU 效果最好，测试准确率为 96.18%。Sigmoid 效果最差，主要原因是 Sigmoid 容易进入饱和区，梯度变小，收敛速度会变慢。

Tanh 比 Sigmoid 好一些，因为它的输出以 0 为中心，但也存在饱和问题。LeakyReLU 和 PReLU 在负半轴仍保留梯度，所以一般比普通 Sigmoid 更容易训练。

## 实验五：PReLU 激活函数与导数分析

PReLU 和 ReLU 的区别在负半轴。ReLU 在负半轴输出为 0，导数也为 0；PReLU 在负半轴保留一个可学习斜率 `a`。

本项目生成的 `prelu_function.csv` 使用初始值 `a = 0.25`，部分数据如下：

```text
x,y
-5.000000,-1.250000
-4.975000,-1.243750
...
0.000000,0.000000
0.025000,0.025000
```

`prelu_derivative.csv` 中可以看到，负半轴导数为 0.25，正半轴导数为 1：

```text
x,y
-5.000000,0.250000
...
0.000000,0.250000
0.025000,1.000000
```

训练结束后，PReLU 的 `alpha` 变为 -0.0272，说明这个参数确实参与了训练。这里没有对 `alpha` 做非负约束，所以它可以被优化到负数。它的作用是让模型自己决定负半轴的斜率，从而缓解 ReLU 负半轴梯度为 0 的问题。

## 实验结果汇总

| 类型 | 实验 | loss | 训练准确率 | 测试准确率 |
| --- | --- | ---: | ---: | ---: |
| scratch-linear | 1 层线性网络 | 0.3803 | 89.90% | 90.44% |
| scratch-linear | 2 层线性网络 | 0.2775 | 92.24% | 92.01% |
| scratch-linear | 3 层线性网络 | 0.2821 | 91.82% | 91.53% |
| scratch-linear | 5 层线性网络 | 0.2958 | 91.64% | 91.38% |
| scratch-mlp-depth | 1 个隐藏层 | 0.1266 | 96.50% | 96.04% |
| scratch-mlp-depth | 2 个隐藏层 | 0.0761 | 97.81% | 96.85% |
| scratch-mlp-depth | 3 个隐藏层 | 0.0674 | 98.07% | 97.29% |
| scratch-mlp-depth | 5 个隐藏层 | 0.0691 | 97.88% | 96.84% |
| scratch-mlp | ReLU，隐藏单元 64 | 0.1957 | 94.52% | 94.20% |
| scratch-mlp | ReLU，隐藏单元 128 | 0.1712 | 95.21% | 95.05% |
| scratch-mlp | ReLU，隐藏单元 256 | 0.1302 | 96.33% | 96.10% |
| scratch-mlp | ReLU，隐藏单元 512 | 0.1012 | 97.19% | 96.56% |
| concise-mlp | ReLU | 0.1281 | 96.51% | 96.18% |
| concise-mlp | Sigmoid | 0.2769 | 92.16% | 92.20% |
| concise-mlp | Tanh | 0.1807 | 94.86% | 94.63% |
| concise-mlp | LeakyReLU | 0.1331 | 96.17% | 95.79% |
| concise-mlp | PReLU | 0.1314 | 96.33% | 95.88% |

## 实验结论

1. 纯线性网络增加层数后，效果没有稳定提升，因为多层线性变换本质上仍可合并成一个线性变换。
2. 加入 ReLU 后，MLP 的分类效果明显提高。3 个隐藏层、每层 256 个单元时测试准确率达到 97.29%。
3. 隐藏单元数越多，模型容量越大，本实验中准确率也随之提高。但参数量和训练成本也会增加。
4. 不同激活函数会影响梯度传播和收敛效果。本次实验中 ReLU 最好，Sigmoid 最差。
5. PReLU 的负半轴斜率是可学习参数，本次训练后 `alpha=-0.0272`，说明它确实被优化器更新了。

## 遇到的问题与解决方法

1. MNIST 数据文件需要解压  
   `tch::vision::mnist::load_dir` 读取的是解压后的 IDX 文件，所以程序先下载 `.gz` 文件，再解压成 MNIST loader 需要的文件名。

2. PReLU 参数需要注册到 `VarStore`  
   如果把 `a` 写成普通常数，它不会参与训练。现在使用 `vs.var("alpha", ...)` 定义，所以优化器可以更新它。

3. 增加隐藏层后结果会有波动  
   本次实验中 3 个隐藏层效果最好，5 个隐藏层没有继续提升。我认为这是因为更深的网络参数更多，在相同 epoch 下不一定训练得更充分。
