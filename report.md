# Rust + tch-rs MLP 实验报告

仓库地址：https://github.com/silverenternal/d2l3

## 实验目的

这次作业参考了 d2l 里 `mlp-scratch` 和 `mlp-concise` 两种写法。我没有直接照搬框架封装好的模型，而是分别写了一个手动参数版本和一个 `tch::nn` 版本，用来做 MNIST 分类。

我主要跑了四组对比：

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

这里使用 MNIST，主要是因为 `tch-rs` 自带 MNIST 加载函数，能少写一些和实验无关的数据读取代码。Fashion-MNIST 文件格式类似，但这次没有另外实现加载函数。

## 关键代码片段

### scratch 版本 forward 逻辑

scratch 版本没有使用 `nn::linear`，而是自己保存每层的权重和偏置。核心就是循环做 `xW+b`，中间层根据配置决定要不要接 ReLU。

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

这里 `ScratchActivation::None` 就是纯线性网络，`ScratchActivation::Relu` 就是普通 MLP。

### 线性深度网络

线性深度网络只改变线性层数量，不添加非线性函数。我用这个实验主要是想验证“多层线性仍然等价于一层线性”这一点。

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

简洁版本使用 `tch::nn::seq` 搭建 MLP。激活函数没有分成多个模型文件，而是通过 `match` 统一切换。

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

代码中 `a` 对应 `alpha`。它不是普通常数，而是放在 `VarStore` 里的可学习参数。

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

训练时每个 batch 先算 logits 和交叉熵 loss，然后调用 `backward_step` 完成反向传播和参数更新。

```rust
let logits = model.forward_t(&images, true);
let loss = logits.cross_entropy_for_logits(&labels);

opt.backward_step(&loss);
```

每个 epoch 结束后，我再用更新后的模型重新扫训练集和测试集。这样表里的训练准确率就是最终模型的准确率，不是训练过程中 batch 的平均值。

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

这一组只使用线性层，层与层之间没有激活函数。结果来自当前项目中的 `results.md`。

| 层数 | loss | 训练准确率 | 测试准确率 |
| ---: | ---: | ---: | ---: |
| 1 | 0.3803 | 89.90% | 90.44% |
| 2 | 0.2775 | 92.24% | 92.01% |
| 3 | 0.2821 | 91.82% | 91.53% |
| 5 | 0.2958 | 91.64% | 91.38% |

从结果看，线性层数增加后，测试准确率没有持续上升。2 层最好，3 层和 5 层反而略低。原因是多个线性变换复合后仍然等价于一个线性变换：

```text
y = W3(W2(W1x + b1) + b2) + b3
```

最终仍可以写成：

```text
y = Wx + b
```

所以如果中间不加非线性函数，网络变深并不等于表达能力真的变强。

## 实验二：MLP 增加隐藏层数量

这一组固定每个隐藏层宽度为 256，激活函数使用 ReLU，只改变隐藏层数量。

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

从结果看，1 个隐藏层到 3 个隐藏层时，测试准确率从 96.04% 提高到 97.29%。这说明加了 ReLU 后，增加隐藏层确实能带来更强的表达能力。

不过 5 个隐藏层没有继续提升，测试准确率是 96.84%。我理解是更深的网络参数更多，优化也更难；在只训练 2 个 epoch 的情况下，不一定比 3 个隐藏层更好。

## 实验三：改变隐藏层单元数量

这一组固定为一层隐藏层，激活函数为 ReLU，只改变隐藏单元数量。

| 隐藏单元数 | loss | 训练准确率 | 测试准确率 |
| ---: | ---: | ---: | ---: |
| 64 | 0.1957 | 94.52% | 94.20% |
| 128 | 0.1712 | 95.21% | 95.05% |
| 256 | 0.1302 | 96.33% | 96.10% |
| 512 | 0.1012 | 97.19% | 96.56% |

隐藏单元数从 64 增加到 512 后，测试准确率从 94.20% 提高到 96.56%。这个趋势比较明显，说明隐藏单元变多后模型容量确实更大。

不过这也不是越大越好。宽度变大以后参数量和训练时间都会增加，如果继续训练更多 epoch，也要注意过拟合。

## 实验四：不同激活函数对比

这一组使用 `tch::nn::seq` 构建 MLP，结构固定为：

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

这组结果里 ReLU 最高，测试准确率为 96.18%。Sigmoid 最低，只有 92.20%。我觉得主要原因是 Sigmoid 容易进入饱和区，梯度变小以后收敛会慢一些。

Tanh 比 Sigmoid 好一些，因为输出以 0 为中心，但它也有饱和问题。LeakyReLU 和 PReLU 在负半轴还保留梯度，所以训练起来通常比 Sigmoid 顺一些。

## 实验五：PReLU 激活函数与导数分析

PReLU 和 ReLU 的主要区别在负半轴。ReLU 在负半轴输出为 0，导数也为 0；PReLU 在负半轴保留一个可学习斜率 `a`。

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

训练结束后，PReLU 的 `alpha` 变为 -0.0272，说明这个参数确实参与了训练。这里没有对 `alpha` 做非负约束，所以它可以被优化到负数。它的意义是让模型自己调整负半轴斜率，而不是像 ReLU 那样直接把负半轴梯度变成 0。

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

从这次结果看，纯线性网络增加层数后效果没有稳定提升，和“多层线性仍然等价于单层线性”的结论一致。加入 ReLU 后，MLP 的效果明显好很多，3 个隐藏层、每层 256 个单元时测试准确率达到 97.29%。

隐藏单元数量增加也能提升效果，512 个隐藏单元时测试准确率为 96.56%。不过这会带来更多参数和更长训练时间。激活函数方面，ReLU 在这次实验中表现最好，Sigmoid 最差。PReLU 的 `alpha` 最后变为 -0.0272，说明可学习参数确实被优化器更新了。

## 遇到的问题与解决方法

1. MNIST 数据文件需要解压  
   `tch::vision::mnist::load_dir` 读取的是解压后的 IDX 文件，所以程序里先下载 `.gz` 文件，再解压成 loader 需要的文件名。

2. PReLU 参数需要注册到 `VarStore`  
   如果把 `a` 写成普通常数，它不会参与训练。现在使用 `vs.var("alpha", ...)` 定义，所以优化器可以更新它。

3. 增加隐藏层后结果会有波动  
   本次实验中 3 个隐藏层效果最好，5 个隐藏层没有继续提升。我认为这和训练轮数较少有关，更深的网络在相同 epoch 下不一定训练得更充分。
