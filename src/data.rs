use std::fs::{self, File};
use std::io;
use std::path::Path;

use anyhow::{Context, Result};
use flate2::read::GzDecoder;
use tch::vision::{dataset::Dataset, mnist};

const MNIST_BASE_URL: &str = "https://storage.googleapis.com/cvdf-datasets/mnist";

const MNIST_FILES: [(&str, &str); 4] = [
    ("train-images-idx3-ubyte", "train-images-idx3-ubyte.gz"),
    ("train-labels-idx1-ubyte", "train-labels-idx1-ubyte.gz"),
    ("t10k-images-idx3-ubyte", "t10k-images-idx3-ubyte.gz"),
    ("t10k-labels-idx1-ubyte", "t10k-labels-idx1-ubyte.gz"),
];

pub fn load_mnist(data_dir: &Path) -> Result<Dataset> {
    ensure_mnist(data_dir)?;
    let dataset = mnist::load_dir(data_dir)
        .with_context(|| format!("failed to load MNIST from {}", data_dir.display()))?;

    println!(
        "MNIST: train_images={:?} train_labels={:?} test_images={:?} test_labels={:?}",
        dataset.train_images.size(),
        dataset.train_labels.size(),
        dataset.test_images.size(),
        dataset.test_labels.size()
    );

    Ok(dataset)
}

fn ensure_mnist(data_dir: &Path) -> Result<()> {
    fs::create_dir_all(data_dir)
        .with_context(|| format!("failed to create {}", data_dir.display()))?;

    // tch 的 MNIST 读取函数需要解压后的 IDX 文件。
    for (raw_name, gz_name) in MNIST_FILES {
        let raw_path = data_dir.join(raw_name);
        if raw_path.exists() {
            continue;
        }

        let url = format!("{MNIST_BASE_URL}/{gz_name}");
        println!("downloading {url}");
        download_and_decompress(&url, &raw_path)
            .with_context(|| format!("failed to download {url}"))?;
    }

    Ok(())
}

fn download_and_decompress(url: &str, output_path: &Path) -> Result<()> {
    let mut response = ureq::get(url).call()?;
    let compressed = response.body_mut().read_to_vec()?;
    let mut decoder = GzDecoder::new(&compressed[..]);
    let mut output = File::create(output_path)
        .with_context(|| format!("failed to create {}", output_path.display()))?;
    io::copy(&mut decoder, &mut output)
        .with_context(|| format!("failed to decompress into {}", output_path.display()))?;
    Ok(())
}
