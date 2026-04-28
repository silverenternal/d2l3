use anyhow::Result;
use tch::nn::{self, ModuleT};
use tch::vision::dataset::Dataset;
use tch::{Device, Tensor};

use crate::train::{ExperimentResult, ExperimentSpec, TrainConfig, train_classifier};

const INPUT_DIM: i64 = 784;
const OUTPUT_DIM: i64 = 10;
const DEFAULT_HIDDEN_UNITS: i64 = 128;

#[derive(Debug, Clone, Copy)]
enum ScratchActivation {
    None,
    Relu,
}

#[derive(Debug)]
pub struct ScratchMlp {
    weights: Vec<Tensor>,
    biases: Vec<Tensor>,
    activation: ScratchActivation,
}

impl ScratchMlp {
    fn new(vs: &nn::Path<'_>, dims: &[i64], activation: ScratchActivation) -> Self {
        let mut weights = Vec::new();
        let mut biases = Vec::new();

        for (idx, pair) in dims.windows(2).enumerate() {
            let in_dim = pair[0];
            let out_dim = pair[1];
            let layer_vs = vs / format!("layer_{idx}");
            // scratch 版本不使用 nn::linear，直接保存 W 和 b。
            let stdev = match activation {
                ScratchActivation::Relu => (2.0 / in_dim as f64).sqrt(),
                ScratchActivation::None => (1.0 / in_dim as f64).sqrt(),
            };

            weights.push(layer_vs.randn("weight", &[in_dim, out_dim], 0.0, stdev));
            biases.push(layer_vs.zeros("bias", &[out_dim]));
        }

        Self {
            weights,
            biases,
            activation,
        }
    }

    fn linear_depth(vs: &nn::Path<'_>, linear_layers: usize, hidden_units: i64) -> Self {
        let dims = dims_for(linear_layers, hidden_units);
        Self::new(vs, &dims, ScratchActivation::None)
    }

    fn relu_mlp(vs: &nn::Path<'_>, hidden_units: i64) -> Self {
        let dims = [INPUT_DIM, hidden_units, OUTPUT_DIM];
        Self::new(vs, &dims, ScratchActivation::Relu)
    }

    fn relu_mlp_depth(vs: &nn::Path<'_>, hidden_layers: usize, hidden_units: i64) -> Self {
        let mut dims = Vec::with_capacity(hidden_layers + 2);
        dims.push(INPUT_DIM);
        for _ in 0..hidden_layers {
            dims.push(hidden_units);
        }
        dims.push(OUTPUT_DIM);
        Self::new(vs, &dims, ScratchActivation::Relu)
    }
}

impl ModuleT for ScratchMlp {
    fn forward_t(&self, xs: &Tensor, _train: bool) -> Tensor {
        let mut hidden = xs.shallow_clone();
        for idx in 0..self.weights.len() {
            hidden = hidden.matmul(&self.weights[idx]) + &self.biases[idx];

            // 最后一层输出 logits，不再接激活函数。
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

pub fn run_experiments(
    dataset: &Dataset,
    device: Device,
    config: &TrainConfig,
) -> Result<Vec<ExperimentResult>> {
    let mut results = Vec::new();

    for linear_layers in [1_usize, 2, 3, 5] {
        let vs = nn::VarStore::new(device);
        let model = ScratchMlp::linear_depth(&vs.root(), linear_layers, DEFAULT_HIDDEN_UNITS);
        let spec = ExperimentSpec {
            family: "scratch-linear".to_string(),
            name: format!("{linear_layers} 层线性网络"),
            details: format!(
                "纯线性网络；线性层数={linear_layers}；隐藏层宽度={DEFAULT_HIDDEN_UNITS}；无激活函数"
            ),
        };
        results.push(train_classifier(spec, &model, &vs, dataset, config)?);
    }

    for hidden_layers in [1_usize, 2, 3, 5] {
        let vs = nn::VarStore::new(device);
        let model = ScratchMlp::relu_mlp_depth(&vs.root(), hidden_layers, 256);
        let spec = ExperimentSpec {
            family: "scratch-mlp-depth".to_string(),
            name: format!("{hidden_layers} 个隐藏层"),
            details: format!("手写参数；隐藏层数量={hidden_layers}；每层宽度=256；激活函数=ReLU"),
        };
        results.push(train_classifier(spec, &model, &vs, dataset, config)?);
    }

    for hidden_units in [64_i64, 128, 256, 512] {
        let vs = nn::VarStore::new(device);
        let model = ScratchMlp::relu_mlp(&vs.root(), hidden_units);
        let spec = ExperimentSpec {
            family: "scratch-mlp".to_string(),
            name: format!("ReLU，隐藏单元 {hidden_units}"),
            details: format!("手写参数；线性层数=2；隐藏层宽度={hidden_units}；激活函数=ReLU"),
        };
        results.push(train_classifier(spec, &model, &vs, dataset, config)?);
    }

    Ok(results)
}

fn dims_for(linear_layers: usize, hidden_units: i64) -> Vec<i64> {
    assert!(linear_layers >= 1);

    let mut dims = Vec::with_capacity(linear_layers + 1);
    dims.push(INPUT_DIM);
    for _ in 1..linear_layers {
        dims.push(hidden_units);
    }
    dims.push(OUTPUT_DIM);
    dims
}
