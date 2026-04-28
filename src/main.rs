mod activations;
mod data;
mod mlp_concise;
mod mlp_scratch;
mod plot_data;
mod train;

use std::path::Path;

use anyhow::Result;
use tch::Device;

use crate::activations::PRELU_INITIAL_SLOPE;
use crate::train::{TrainConfig, write_results_markdown};

fn main() -> Result<()> {
    tch::manual_seed(42);

    let config = TrainConfig::default();
    let device = Device::cuda_if_available();

    plot_data::write_prelu_csvs(
        Path::new("prelu_function.csv"),
        Path::new("prelu_derivative.csv"),
        PRELU_INITIAL_SLOPE,
    )?;

    println!("device: {device:?}");
    println!(
        "训练配置: epochs={} batch_size={} lr={} optimizer=Adam",
        config.epochs, config.batch_size, config.lr
    );

    let dataset = data::load_mnist(Path::new("data"))?;

    let mut results = Vec::new();
    results.extend(mlp_scratch::run_experiments(&dataset, device, &config)?);
    results.extend(mlp_concise::run_experiments(&dataset, device, &config)?);

    write_results_markdown(Path::new("results.md"), &results, &config)?;

    println!();
    println!("结果已写入 results.md");
    println!("PReLU 曲线数据已写入 prelu_function.csv 和 prelu_derivative.csv");

    Ok(())
}
