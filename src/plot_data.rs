use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::Result;

use crate::activations::{prelu_derivative, prelu_value};

pub fn write_prelu_csvs(function_path: &Path, derivative_path: &Path, alpha: f64) -> Result<()> {
    write_curve(function_path, |x| prelu_value(x, alpha))?;
    write_curve(derivative_path, |x| prelu_derivative(x, alpha))?;
    Ok(())
}

fn write_curve(path: &Path, f: impl Fn(f64) -> f64) -> Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    writeln!(writer, "x,y")?;

    let points = 400;
    for i in 0..=points {
        let x = -5.0 + 10.0 * (i as f64) / (points as f64);
        writeln!(writer, "{x:.6},{:.6}", f(x))?;
    }

    Ok(())
}
