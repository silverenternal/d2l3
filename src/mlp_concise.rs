use anyhow::Result;
use tch::nn::{self, Module, ModuleT};
use tch::vision::dataset::Dataset;
use tch::{Device, Tensor};

use crate::activations::{ActivationKind, PRELU_INITIAL_SLOPE, prelu};
use crate::train::{ExperimentResult, ExperimentSpec, TrainConfig, train_classifier};

const INPUT_DIM: i64 = 784;
const OUTPUT_DIM: i64 = 10;
const HIDDEN_UNITS: i64 = 256;

#[derive(Debug)]
pub struct ConciseMlp {
    seq: nn::Sequential,
    prelu_alpha: Option<Tensor>,
}

impl ConciseMlp {
    fn new(vs: &nn::Path<'_>, activation: ActivationKind) -> Self {
        let mut seq = nn::seq().add(nn::linear(
            vs / "layer_0",
            INPUT_DIM,
            HIDDEN_UNITS,
            Default::default(),
        ));

        let mut prelu_alpha = None;

        seq = match activation {
            ActivationKind::Relu => seq.add_fn(|xs| xs.relu()),
            ActivationKind::Sigmoid => seq.add_fn(|xs| xs.sigmoid()),
            ActivationKind::Tanh => seq.add_fn(|xs| xs.tanh()),
            ActivationKind::LeakyRelu => seq.add_fn(|xs| xs.leaky_relu()),
            ActivationKind::PRelu => {
                // alpha 放在 VarStore 中，因此会和其他参数一起被优化器更新。
                let alpha = (vs / "prelu").var("alpha", &[1], nn::Init::Const(PRELU_INITIAL_SLOPE));
                let alpha_for_forward = alpha.shallow_clone();
                prelu_alpha = Some(alpha);
                seq.add_fn(move |xs| prelu(xs, &alpha_for_forward))
            }
        };

        seq = seq.add(nn::linear(
            vs / "layer_1",
            HIDDEN_UNITS,
            OUTPUT_DIM,
            Default::default(),
        ));

        Self { seq, prelu_alpha }
    }

    fn prelu_alpha_value(&self) -> Option<f64> {
        self.prelu_alpha
            .as_ref()
            .map(|alpha| alpha.double_value(&[0]))
    }
}

impl ModuleT for ConciseMlp {
    fn forward_t(&self, xs: &Tensor, _train: bool) -> Tensor {
        self.seq.forward(xs)
    }
}

pub fn run_experiments(
    dataset: &Dataset,
    device: Device,
    config: &TrainConfig,
) -> Result<Vec<ExperimentResult>> {
    let mut results = Vec::new();

    for activation in [
        ActivationKind::Relu,
        ActivationKind::Sigmoid,
        ActivationKind::Tanh,
        ActivationKind::LeakyRelu,
        ActivationKind::PRelu,
    ] {
        let vs = nn::VarStore::new(device);
        let model = ConciseMlp::new(&vs.root(), activation);
        let spec = ExperimentSpec {
            family: "concise-mlp".to_string(),
            name: format!("激活函数 {}", activation.name()),
            details: format!(
                "使用 tch::nn::seq；线性层数=2；隐藏层宽度={HIDDEN_UNITS}；激活函数={}",
                activation.name()
            ),
        };

        let mut result = train_classifier(spec, &model, &vs, dataset, config)?;
        if let Some(alpha) = model.prelu_alpha_value() {
            result.note = Some(format!("PReLU 学到的 alpha={alpha:.4}"));
        }
        results.push(result);
    }

    Ok(results)
}
