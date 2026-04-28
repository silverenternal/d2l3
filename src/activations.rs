use tch::Tensor;

pub const PRELU_INITIAL_SLOPE: f64 = 0.25;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActivationKind {
    Relu,
    Sigmoid,
    Tanh,
    LeakyRelu,
    PRelu,
}

impl ActivationKind {
    pub fn name(self) -> &'static str {
        match self {
            ActivationKind::Relu => "ReLU",
            ActivationKind::Sigmoid => "Sigmoid",
            ActivationKind::Tanh => "Tanh",
            ActivationKind::LeakyRelu => "LeakyReLU",
            ActivationKind::PRelu => "PReLU",
        }
    }
}

pub fn prelu(xs: &Tensor, alpha: &Tensor) -> Tensor {
    xs.relu() - alpha * xs.neg().relu()
}

pub fn prelu_value(x: f64, alpha: f64) -> f64 {
    if x > 0.0 { x } else { alpha * x }
}

pub fn prelu_derivative(x: f64, alpha: f64) -> f64 {
    if x > 0.0 { 1.0 } else { alpha }
}
