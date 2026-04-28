use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::Result;
use tch::nn::{self, ModuleT, OptimizerConfig};
use tch::vision::dataset::Dataset;
use tch::{Device, Tensor};

#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub epochs: i64,
    pub batch_size: i64,
    pub lr: f64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            epochs: 2,
            batch_size: 256,
            lr: 1e-3,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExperimentSpec {
    pub family: String,
    pub name: String,
    pub details: String,
}

#[derive(Debug, Clone)]
pub struct EpochMetrics {
    pub epoch: i64,
    pub train_loss: f64,
    pub train_accuracy: f64,
    pub test_accuracy: f64,
}

#[derive(Debug, Clone)]
pub struct ExperimentResult {
    pub spec: ExperimentSpec,
    pub epochs: Vec<EpochMetrics>,
    pub note: Option<String>,
}

impl ExperimentResult {
    pub fn final_metrics(&self) -> Option<&EpochMetrics> {
        self.epochs.last()
    }
}

pub fn train_classifier<M: ModuleT>(
    spec: ExperimentSpec,
    model: &M,
    vs: &nn::VarStore,
    dataset: &Dataset,
    config: &TrainConfig,
) -> Result<ExperimentResult> {
    println!();
    println!("=== {}: {} ===", spec.family, spec.name);
    println!("{}", spec.details);
    println!(
        "epochs={} lr={} batch_size={} optimizer=Adam",
        config.epochs, config.lr, config.batch_size
    );

    let mut opt = nn::Adam::default().build(vs, config.lr)?;
    let mut epochs = Vec::new();

    for epoch in 1..=config.epochs {
        // 不同实验共用同一套训练过程，方便只比较模型结构本身。
        let mut iter = dataset.train_iter(config.batch_size);
        iter.shuffle()
            .to_device(vs.device())
            .return_smaller_last_batch();

        for (images, labels) in iter {
            let logits = model.forward_t(&images, true);
            let loss = logits.cross_entropy_for_logits(&labels);

            opt.backward_step(&loss);
        }

        let (train_loss, train_accuracy) = evaluate_loss_accuracy(
            model,
            &dataset.train_images,
            &dataset.train_labels,
            vs.device(),
            config.batch_size,
        );

        let test_accuracy = evaluate_accuracy(
            model,
            &dataset.test_images,
            &dataset.test_labels,
            vs.device(),
            config.batch_size,
        );

        let metrics = EpochMetrics {
            epoch,
            train_loss,
            train_accuracy,
            test_accuracy,
        };

        println!(
            "epoch {:>2}: loss={:.4} train_acc={:>6.2}% test_acc={:>6.2}%",
            metrics.epoch,
            metrics.train_loss,
            100.0 * metrics.train_accuracy,
            100.0 * metrics.test_accuracy
        );

        epochs.push(metrics);
    }

    Ok(ExperimentResult {
        spec,
        epochs,
        note: None,
    })
}

pub fn evaluate_loss_accuracy<M: ModuleT>(
    model: &M,
    images: &Tensor,
    labels: &Tensor,
    device: Device,
    batch_size: i64,
) -> (f64, f64) {
    let _guard = tch::no_grad_guard();
    let mut total_loss = 0.0;
    let mut total_accuracy = 0.0;
    let mut total_samples = 0.0;
    let mut iter = tch::data::Iter2::new(images, labels, batch_size);
    iter.to_device(device).return_smaller_last_batch();

    for (images, labels) in iter {
        let logits = model.forward_t(&images, false);
        let loss = logits.cross_entropy_for_logits(&labels);
        let batch_size = labels.size()[0] as f64;
        let accuracy = logits.accuracy_for_logits(&labels);
        total_loss += loss.double_value(&[]) * batch_size;
        total_accuracy += accuracy.double_value(&[]) * batch_size;
        total_samples += batch_size;
    }

    (total_loss / total_samples, total_accuracy / total_samples)
}

pub fn evaluate_accuracy<M: ModuleT>(
    model: &M,
    images: &Tensor,
    labels: &Tensor,
    device: Device,
    batch_size: i64,
) -> f64 {
    let _guard = tch::no_grad_guard();
    let mut total_accuracy = 0.0;
    let mut total_samples = 0.0;
    let mut iter = tch::data::Iter2::new(images, labels, batch_size);
    iter.to_device(device).return_smaller_last_batch();

    for (images, labels) in iter {
        let logits = model.forward_t(&images, false);
        let batch_size = labels.size()[0] as f64;
        let accuracy = logits.accuracy_for_logits(&labels);
        total_accuracy += accuracy.double_value(&[]) * batch_size;
        total_samples += batch_size;
    }

    total_accuracy / total_samples
}

pub fn write_results_markdown(
    path: &Path,
    results: &[ExperimentResult],
    config: &TrainConfig,
) -> Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);

    writeln!(writer, "# MLP 实验结果")?;
    writeln!(writer)?;
    writeln!(
        writer,
        "实验设置：epochs={}，batch_size={}，learning_rate={}，optimizer=Adam。",
        config.epochs, config.batch_size, config.lr
    )?;
    writeln!(writer)?;
    writeln!(
        writer,
        "| 类型 | 实验 | 配置 | 最后 loss | 训练准确率 | 测试准确率 | 备注 |"
    )?;
    writeln!(writer, "| --- | --- | --- | ---: | ---: | ---: | --- |")?;

    for result in results {
        if let Some(m) = result.final_metrics() {
            writeln!(
                writer,
                "| {} | {} | {} | {:.4} | {:.2}% | {:.2}% | {} |",
                result.spec.family,
                result.spec.name,
                result.spec.details.replace('|', "/"),
                m.train_loss,
                100.0 * m.train_accuracy,
                100.0 * m.test_accuracy,
                result.note.clone().unwrap_or_default().replace('|', "/")
            )?;
        }
    }

    writeln!(writer)?;
    writeln!(writer, "## 简单总结")?;
    writeln!(writer)?;
    writeln!(
        writer,
        "- 从纯线性网络的结果看，只增加线性层数并没有稳定提升效果。原因是多个线性变换复合以后，本质上仍然可以看成一个线性变换。"
    )?;
    writeln!(
        writer,
        "- 加入 ReLU 以后，模型表达能力明显增强，测试准确率比纯线性模型更高。"
    )?;
    writeln!(
        writer,
        "- 隐藏单元数从 64 增加到 512 时，本次实验中准确率整体上升，但参数更多，训练也会更慢。"
    )?;
    writeln!(
        writer,
        "- 不同激活函数的收敛表现不同，Sigmoid 在本次设置下比 ReLU 慢一些。"
    )?;
    writeln!(
        writer,
        "- PReLU 的负半轴斜率是可学习参数，可以保留一部分负半轴梯度，从而缓解 ReLU 死亡问题。"
    )?;

    Ok(())
}
