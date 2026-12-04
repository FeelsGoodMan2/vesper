//! Series X SDR 4K profiles for the title's PC FidelityFX dispatch.
use anyhow::{Context, Result, ensure};
use vesper_loader::PreparedImage;

const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const SDR_MODE: u32 = 0x0615_c100;
const STOCK_SDR_MODE: [u8; 16] = [0, 15, 0, 0, 112, 8, 0, 0, 60, 0, 0, 0, 1, 0, 0, 0];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FsrPreset {
    Native,
    Quality,
    Balanced,
    Performance,
    UltraPerformance,
}

impl FsrPreset {
    pub(super) fn requested() -> Result<Option<Self>> {
        let raw = match std::env::var("VESPER_FSR") {
            Ok(v) if !v.trim().is_empty() => Ok(v),
            Ok(_) | Err(std::env::VarError::NotPresent) => std::env::var("VESPER_FSR_4K"),
            Err(error) => Err(error),
        };
        match raw {
            Err(std::env::VarError::NotPresent) => Ok(None),
            Ok(name) => {
                let norm = name.trim().to_ascii_lowercase();
                if norm.is_empty() || norm == "0" || norm == "off" || norm == "none" {
                    return Ok(None);
                }
                Self::from_name(&norm).map(Some).with_context(|| {
                    format!(
                        "VESPER_FSR={name}: expected native, quality, balanced, performance, ultra_performance or off"
                    )
                })
            }
            Err(error) => Err(error.into()),
        }
    }

    pub(super) fn from_name(name: &str) -> Option<Self> {
        match name {
            "native" | "nativeaa" | "native_aa" => Some(Self::Native),
            "quality" => Some(Self::Quality),
            "balanced" => Some(Self::Balanced),
            "performance" => Some(Self::Performance),
            "ultra_performance" | "ultraperformance" | "ultra-performance" | "ultra_perf" => {
                Some(Self::UltraPerformance)
            }
            _ => None,
        }
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Quality => "quality",
            Self::Balanced => "balanced",
            Self::Performance => "performance",
            Self::UltraPerformance => "ultra_performance",
        }
    }

    pub(super) fn display_name(self) -> &'static str {
        match self {
            Self::Native => "Native AA",
            Self::Quality => "Quality",
            Self::Balanced => "Balanced",
            Self::Performance => "Performance",
            Self::UltraPerformance => "Ultra Perf",
        }
    }

    /// SDK quality mode recorded in the title's upscaler state.
    ///
    /// When a smart-tier render scale exceeds standard Quality (`2/3`), e.g.
    /// `0.75` (`1920x1080 -> 2560x1440`), report mode `0` (Native AA) so any
    /// SDK max-render allocation query covers the full output extent while our
    /// patched float scale drives the exact internal resolution.
    pub(super) fn mode_for(self, output: [u32; 2]) -> u8 {
        if self.render_scale_for(output) > (2.0 / 3.0) + 1e-4 {
            return 0;
        }
        match self {
            Self::Native => 0,
            Self::Quality => 1,
            Self::Balanced => 2,
            Self::Performance => 3,
            Self::UltraPerformance => 4,
        }
    }

    /// Smart-tier render scale for `output`:
    /// - 4K (`3840x2160`): Quality = `2560x1440` (`2/3`), Balanced = `2258x1270` (`1/1.7`),
    ///   Performance = `1920x1080` (`0.5`), Ultra Perf = `1280x720` (`1/3`).
    /// - 1440p (`2560x1440`): Quality = `1920x1080` (`0.75`), Balanced = `1706x960` (`2/3`),
    ///   Performance = `1280x720` (`0.5`).
    /// - 1080p (`1920x1080`): Quality = `1280x720` (`2/3`), Balanced = `1129x635` (`1/1.7`),
    ///   Performance = `960x540` (`0.5`).
    pub(super) fn render_scale_for(self, output: [u32; 2]) -> f32 {
        let is_1440p = output[0] == 2560 && output[1] == 1440;
        match self {
            Self::Native => 1.0,
            Self::Quality if is_1440p => 0.75,
            Self::Quality => 2.0 / 3.0,
            Self::Balanced if is_1440p => 2.0 / 3.0,
            Self::Balanced => 1.0 / 1.7,
            Self::Performance => 0.5,
            Self::UltraPerformance => 1.0 / 3.0,
        }
    }

    pub(super) fn render_size(self, output: [u32; 2]) -> [u32; 2] {
        let scale = self.render_scale_for(output);
        output.map(|size| (size as f32 * scale) as u32)
    }
}

pub(super) fn prepare_fsr_4k(
    image: &mut PreparedImage,
    preset: FsrPreset,
    output: [u32; 2],
) -> Result<()> {
    ensure!(
        image.original_hash.to_hex().as_str() == RETAIL_BUILD,
        "FSR at 4K is unavailable for this retail game build"
    );
    ensure!(
        *field::<16>(image, SDR_MODE)? == STOCK_SDR_MODE,
        "Unexpected Series X SDR mode"
    );
    ensure!(
        *field::<4>(image, 0x0615_d95c)? == (2.0f32 / 3.0).to_le_bytes(),
        "Unexpected Series X FSR scene scale"
    );
    ensure!(
        *field::<8>(image, 0x007e_9421)? == [0xb8, 6, 0, 0, 0, 0x0f, 0x45, 0xc1],
        "Unexpected Series X temporal renderer selection"
    );
    ensure!(
        *field::<14>(image, 0x028e_f69a)?
            == [
                0x0f, 0xb6, 0xc0, 0x41, 0x89, 0x86, 0x90, 0, 0, 0, 0x84, 0xc0, 0x75, 0x0a
            ],
        "Unexpected Series X FSR render size selection"
    );
    const NATIVE_LOAD: u32 = 0x028e_f6a8;
    const QUALITY_LOAD: u32 = 0x028e_f6b2;
    let scale = preset.render_scale_for(output);
    let needs_custom_scale = (scale - (2.0f32 / 3.0)).abs() > 1e-4;
    if needs_custom_scale {
        ensure!(
            *field::<10>(image, NATIVE_LOAD)?
                == [0xc5, 0xfa, 0x10, 0x05, 0x28, 0x78, 0x6d, 0x03, 0xeb, 0x08]
                && *field::<8>(image, QUALITY_LOAD)?
                    == [0xc5, 0xfa, 0x10, 0x05, 0xa2, 0xe2, 0x86, 0x03],
            "Unexpected Series X FSR scale instructions"
        );
    }
    let sdk_mode = preset.mode_for(output);
    // The original selector has already run its capability check. An
    // explicit FSR session uses renderer 7 every time it queries this.
    *field::<8>(image, 0x007e_9421)? = [0xb8, 7, 0, 0, 0, 0x90, 0x90, 0x90];
    // Record the SDK mode and jump to the scaled-scene branch.
    *field::<14>(image, 0x028e_f69a)? = [
        0xb8,
        sdk_mode,
        0,
        0,
        0,
        0x41,
        0x89,
        0x86,
        0x90,
        0,
        0,
        0,
        0xeb,
        0x0a,
    ];
    if needs_custom_scale {
        // The jump makes the native-scale instruction unreachable. Reuse
        // its RIP operand bytes for a private literal, leaving the constants
        // used by other passes unchanged.
        let local_scale = NATIVE_LOAD + 4;
        *field::<4>(image, local_scale)? = scale.to_le_bytes();
        let displacement = local_scale as i32 - (QUALITY_LOAD as i32 + 8);
        *field::<4>(image, QUALITY_LOAD + 4)? = displacement.to_le_bytes();
    }
    tracing::info!(
        renderer = 7,
        preset = preset.name(),
        quality = sdk_mode,
        scale,
        expected_render = ?preset.render_size(output),
        ?output,
        "Selected Series X FSR"
    );
    Ok(())
}

fn field<const N: usize>(image: &mut PreparedImage, rva: u32) -> Result<&mut [u8; N]> {
    let offset = image
        .info
        .rva_to_file_offset(rva)
        .context("Display profile field missing")? as usize;
    image
        .bytes
        .get_mut(offset..offset + N)
        .context("Incomplete display profile field")?
        .try_into()
        .context("Invalid display profile field length")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fsr_presets_leave_the_stock_scanout_and_settings_viewport() {
        let Some(path) = std::env::var_os("VESPER_DISPLAY_PROFILE_TEST_IMAGE") else {
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        for (preset, size) in [
            (FsrPreset::Native, [3840, 2160]),
            (FsrPreset::Quality, [2560, 1440]),
            (FsrPreset::Balanced, [2258, 1270]),
            (FsrPreset::Performance, [1920, 1080]),
        ] {
            let mut image = vesper_loader::prepare(&bytes).unwrap();
            let scanout = *field::<5>(&mut image, 0x0247_ad4a).unwrap();
            let settings = *field::<8>(&mut image, 0x0580_48d4).unwrap();
            prepare_fsr_4k(&mut image, preset, [3840, 2160]).unwrap();
            assert_eq!(*field::<16>(&mut image, SDR_MODE).unwrap(), STOCK_SDR_MODE);
            assert_eq!(*field::<5>(&mut image, 0x0247_ad4a).unwrap(), scanout);
            assert_eq!(*field::<8>(&mut image, 0x0580_48d4).unwrap(), settings);
            assert_eq!(
                *field::<4>(&mut image, 0x007e_9422).unwrap(),
                7u32.to_le_bytes()
            );
            assert_eq!(
                *field::<4>(&mut image, 0x028e_f69b).unwrap(),
                u32::from(preset.mode_for([3840, 2160])).to_le_bytes()
            );
            assert_eq!(preset.render_size([3840, 2160]), size);
            let disp = i32::from_le_bytes(*field::<4>(&mut image, 0x028e_f6b6).unwrap());
            let reference = 0x028e_f6ba_u32.wrapping_add_signed(disp);
            let scale = f32::from_le_bytes(*field::<4>(&mut image, reference).unwrap());
            assert_eq!([3840.0, 2160.0].map(|w| (w * scale) as u32), size);
        }
    }

    #[test]
    fn presets_scale_smart_tiers_cleanly() {
        // 4K smart tiers
        assert_eq!(FsrPreset::Native.render_size([3840, 2160]), [3840, 2160]);
        assert_eq!(FsrPreset::Quality.render_size([3840, 2160]), [2560, 1440]);
        assert_eq!(FsrPreset::Balanced.render_size([3840, 2160]), [2258, 1270]);
        assert_eq!(FsrPreset::Performance.render_size([3840, 2160]), [1920, 1080]);
        assert_eq!(FsrPreset::UltraPerformance.render_size([3840, 2160]), [1280, 720]);
        // 1440p smart tiers: Quality = 1080p (0.75x), Balanced = 960p (2/3), Perf = 720p (0.5x)
        assert_eq!(FsrPreset::Native.render_size([2560, 1440]), [2560, 1440]);
        assert_eq!(FsrPreset::Quality.render_size([2560, 1440]), [1920, 1080]);
        assert_eq!(FsrPreset::Quality.mode_for([2560, 1440]), 0);
        assert_eq!(FsrPreset::Balanced.render_size([2560, 1440]), [1706, 960]);
        assert_eq!(FsrPreset::Performance.render_size([2560, 1440]), [1280, 720]);
        // 1080p smart tiers
        assert_eq!(FsrPreset::Quality.render_size([1920, 1080]), [1280, 720]);
        assert_eq!(FsrPreset::Performance.render_size([1920, 1080]), [960, 540]);
        assert_eq!(FsrPreset::from_name("native"), Some(FsrPreset::Native));
        assert_eq!(FsrPreset::from_name("nativeaa"), Some(FsrPreset::Native));
        assert_eq!(FsrPreset::from_name("ultra_performance"), Some(FsrPreset::UltraPerformance));
        assert_eq!(FsrPreset::from_name("ultra"), None);
    }
}
