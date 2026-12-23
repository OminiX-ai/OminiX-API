//! Apple silicon generation detection.
//!
//! Some acceleration choices are only correct on particular generations, so the
//! server identifies the host chip at startup rather than assuming.
//!
//! The distinction that matters here is the Neural Engine. Every Apple silicon
//! Mac has one, but reaching it means a Core ML port — MLX has no ANE backend on
//! any generation. Through M4 that port is not worth making for ASR: the ANE is
//! not fast enough at transformer decode to beat the GPU path, and running it
//! alongside buys little. M5 changes the arithmetic because its GPU gained
//! Neural Accelerators, so GPU and ANE became genuinely separate units worth
//! running concurrently.
//!
//! So ANE use is opt-in on M5 and above, and off elsewhere.

use std::process::Command;

use serde::Serialize;

/// Live telemetry for a single Huawei Ascend NPU card parsed from `npu-smi info`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AscendNpuCard {
    pub npu_id: u32,
    pub chip_id: u32,
    pub name: String,
    pub health: String,
    pub bus_id: String,
    pub power_w: f32,
    pub temp_c: u32,
    pub aicore_pct: u32,
    pub hbm_used_mb: u64,
    pub hbm_total_mb: u64,
}

/// Detected Huawei Ascend NPU hardware snapshot (`npu-smi info`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AscendHardware {
    pub driver_version: String,
    pub chip_name: String,
    pub card_count: usize,
    pub healthy_cards: usize,
    pub total_hbm_mb: u64,
    pub used_hbm_mb: u64,
    pub cards: Vec<AscendNpuCard>,
}

impl AscendHardware {
    /// Probe local Ascend NPUs by running `npu-smi info`.
    /// Returns `None` on non-Ascend hosts or when `npu-smi` is unavailable.
    pub fn detect() -> Option<Self> {
        let output = Command::new("npu-smi").arg("info").output().ok()?;
        if !output.status.success() {
            return None;
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        Self::parse_npu_smi(&stdout)
    }

    /// Parse standard `npu-smi info` table output (Atlas 800T A2 / 910B1..B4 / 910C).
    pub fn parse_npu_smi(output: &str) -> Option<Self> {
        let mut driver_version = String::new();
        let mut cards: Vec<AscendNpuCard> = Vec::new();
        let mut pending: Option<(u32, String, String, f32, u32)> = None;

        for raw_line in output.lines() {
            let line = raw_line.trim();
            if line.contains("Version:") {
                if let Some((_, rest)) = line.split_once("Version:") {
                    driver_version = rest
                        .split_whitespace()
                        .next()
                        .unwrap_or("")
                        .trim_end_matches('|')
                        .to_string();
                }
                continue;
            }
            if !line.starts_with('|') || !line.ends_with('|') {
                continue;
            }
            if line.contains("Process id") || line.contains("No running processes") {
                break;
            }
            let cols: Vec<&str> = line
                .trim_matches('|')
                .split('|')
                .map(str::trim)
                .collect();
            if cols.len() != 3 {
                continue;
            }
            // Skip header rows
            if cols[0].starts_with("NPU") || cols[0].starts_with("Chip") {
                continue;
            }

            if pending.is_none() {
                // Row 1: "<npu_id> <name>" | "<health>" | "<power_w> <temp_c> <hugepages>"
                let mut left = cols[0].split_whitespace();
                let Some(npu_id) = left.next().and_then(|s| s.parse::<u32>().ok()) else {
                    continue;
                };
                let Some(name) = left.next().map(str::to_string) else {
                    continue;
                };
                let health = cols[1].split_whitespace().next().unwrap_or("Unknown").to_string();
                let mut right = cols[2].split_whitespace();
                let power_w = right.next().and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.0);
                let temp_c = right.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
                pending = Some((npu_id, name, health, power_w, temp_c));
            } else if let Some((npu_id, name, health, power_w, temp_c)) = pending.take() {
                // Row 2: "<chip_id>" | "<bus_id>" | "<aicore> <mem_used>/<mem_total> <hbm_used>/<hbm_total>"
                let chip_id = cols[0]
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(0);
                let bus_id = cols[1].split_whitespace().next().unwrap_or("").to_string();
                // Extract the last "<used>/<total>" pair (HBM-Usage(MB)); handle both
                // "3202 / 65536" and 5-digit "59370/ 65536" formatting from npu-smi.
                let normalized = cols[2].replace('/', " / ");
                let tokens: Vec<&str> = normalized.split_whitespace().collect();
                let aicore_pct = tokens
                    .first()
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(0);
                let slash_indices: Vec<usize> = tokens
                    .iter()
                    .enumerate()
                    .filter_map(|(i, t)| (*t == "/").then_some(i))
                    .collect();
                let (hbm_used_mb, hbm_total_mb) = if let Some(&idx) = slash_indices.last() {
                    let used = idx
                        .checked_sub(1)
                        .and_then(|i| tokens.get(i))
                        .and_then(|s| s.parse::<u64>().ok())
                        .unwrap_or(0);
                    let total = tokens
                        .get(idx + 1)
                        .and_then(|s| s.parse::<u64>().ok())
                        .unwrap_or(0);
                    (used, total)
                } else {
                    (0, 0)
                };
                cards.push(AscendNpuCard {
                    npu_id,
                    chip_id,
                    name,
                    health,
                    bus_id,
                    power_w,
                    temp_c,
                    aicore_pct,
                    hbm_used_mb,
                    hbm_total_mb,
                });
            }
        }

        if cards.is_empty() {
            return None;
        }
        let chip_name = cards[0].name.clone();
        let card_count = cards.len();
        let healthy_cards = cards.iter().filter(|c| c.health.eq_ignore_ascii_case("OK")).count();
        let total_hbm_mb = cards.iter().map(|c| c.hbm_total_mb).sum();
        let used_hbm_mb = cards.iter().map(|c| c.hbm_used_mb).sum();
        Some(Self {
            driver_version,
            chip_name,
            card_count,
            healthy_cards,
            total_hbm_mb,
            used_hbm_mb,
            cards,
        })
    }

    pub fn hbm_usage_ratio(&self) -> f64 {
        if self.total_hbm_mb == 0 {
            0.0
        } else {
            self.used_hbm_mb as f64 / self.total_hbm_mb as f64
        }
    }
}

/// Apple silicon generation, as reported by `machdep.cpu.brand_string`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppleChip {
    M1,
    M2,
    M3,
    M4,
    M5,
    /// Newer than we know about — treated as at least M5-capable.
    Newer(u8),
    /// Intel, or a string we could not parse.
    Unknown,
}

impl AppleChip {
    /// Read the CPU brand string and classify it.
    pub fn detect() -> Self {
        let brand = Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .unwrap_or_default();
        Self::from_brand(&brand)
    }

    /// Classify a brand string such as `"Apple M5 Max"`.
    pub fn from_brand(brand: &str) -> Self {
        let brand = brand.trim();
        let Some(rest) = brand.strip_prefix("Apple M") else {
            return AppleChip::Unknown;
        };
        // Take the leading digits: "5 Max" -> 5, "3" -> 3.
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        match digits.parse::<u8>() {
            Ok(1) => AppleChip::M1,
            Ok(2) => AppleChip::M2,
            Ok(3) => AppleChip::M3,
            Ok(4) => AppleChip::M4,
            Ok(5) => AppleChip::M5,
            Ok(n) if n > 5 => AppleChip::Newer(n),
            _ => AppleChip::Unknown,
        }
    }

    /// Generation number, or 0 when unknown.
    pub fn generation(&self) -> u8 {
        match self {
            AppleChip::M1 => 1,
            AppleChip::M2 => 2,
            AppleChip::M3 => 3,
            AppleChip::M4 => 4,
            AppleChip::M5 => 5,
            AppleChip::Newer(n) => *n,
            AppleChip::Unknown => 0,
        }
    }

    /// Whether the GPU cores carry Neural Accelerators (matrix units reached
    /// through Metal 4 tensor ops). Introduced with M5.
    pub fn has_gpu_neural_accelerators(&self) -> bool {
        self.generation() >= 5
    }

    /// Whether offloading ASR encoder work to the Neural Engine is worth doing.
    ///
    /// M5 and later only. On earlier generations the ANE is not a useful second
    /// unit for this workload, and a Core ML port would cost more than it
    /// returns — so the server does not attempt it.
    pub fn ane_useful_for_asr(&self) -> bool {
        self.generation() >= 5
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            AppleChip::M1 => "M1",
            AppleChip::M2 => "M2",
            AppleChip::M3 => "M3",
            AppleChip::M4 => "M4",
            AppleChip::M5 => "M5",
            AppleChip::Newer(_) => "M6+",
            AppleChip::Unknown => "unknown",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_brand_strings() {
        assert_eq!(AppleChip::from_brand("Apple M3"), AppleChip::M3);
        assert_eq!(AppleChip::from_brand("Apple M3 Pro"), AppleChip::M3);
        assert_eq!(AppleChip::from_brand("Apple M4 Max"), AppleChip::M4);
        assert_eq!(AppleChip::from_brand("Apple M5 Max\n"), AppleChip::M5);
        assert_eq!(AppleChip::from_brand("Apple M5 Ultra"), AppleChip::M5);
        assert_eq!(AppleChip::from_brand("Apple M12"), AppleChip::Newer(12));
        assert_eq!(AppleChip::from_brand("Intel Core i9"), AppleChip::Unknown);
        assert_eq!(AppleChip::from_brand(""), AppleChip::Unknown);
    }

    #[test]
    fn ane_is_m5_and_later_only() {
        for chip in [AppleChip::M1, AppleChip::M2, AppleChip::M3, AppleChip::M4] {
            assert!(!chip.ane_useful_for_asr(), "{:?} must not use the ANE", chip);
            assert!(!chip.has_gpu_neural_accelerators());
        }
        assert!(AppleChip::M5.ane_useful_for_asr());
        assert!(AppleChip::Newer(6).ane_useful_for_asr());
        // An unrecognised host stays conservative.
        assert!(!AppleChip::Unknown.ane_useful_for_asr());
    }

    #[test]
    fn parses_ascend_8x910b1_npu_smi_output() {
        let sample = r#"
+------------------------------------------------------------------------------------------------+
| npu-smi 25.3.rc1.2               Version: 25.3.rc1.2                                           |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910B1               | OK            | 90.4        30                0    / 0             |
| 0                         | 0000:C1:00.0  | 12          0    / 0          3202 / 65536         |
+===========================+===============+====================================================+
| 1     910B1               | OK            | 91.9        32                0    / 0             |
| 0                         | 0000:01:00.0  | 5           0    / 0          59370/ 65536         |
+===========================+===============+====================================================+
| NPU     Chip              | Process id    | Process name             | Process memory(MB)      |
+===========================+===============+====================================================+
| No running processes found in NPU 0                                                            |
"#;
        let hw = AscendHardware::parse_npu_smi(sample).expect("parses npu-smi");
        assert_eq!(hw.driver_version, "25.3.rc1.2");
        assert_eq!(hw.chip_name, "910B1");
        assert_eq!(hw.card_count, 2);
        assert_eq!(hw.healthy_cards, 2);
        assert_eq!(hw.total_hbm_mb, 131072);
        assert_eq!(hw.used_hbm_mb, 62572);
        assert_eq!(hw.cards[0].bus_id, "0000:C1:00.0");
        assert_eq!(hw.cards[0].aicore_pct, 12);
        assert_eq!(hw.cards[1].hbm_used_mb, 59370);
    }
}
