//! The simulated telephone channel: band edges, G.711 mu-law against the standard's values, the
//! AGC model, noise at a given SNR, profile parsing, determinism and length. Every signal is
//! synthetic and made here.

use magpie_cli::phone::{
    AGC_MAX_GAIN_DB, AGC_TARGET_DBFS, Channel, DEFAULT_SEED, MULAW_SEGMENT_END, NARROW_RATE, Noise,
    NoiseColor, PhoneProfile, add_noise, agc, level_dbfs, mulaw_decode, mulaw_encode,
    mulaw_roundtrip,
};
use magpie_cli::wav::TARGET_RATE;

/// `n` samples of a sine of `freq` Hz at `rate` Hz whose RMS level is `dbfs`.
#[allow(clippy::cast_possible_truncation, reason = "samples are f32")]
fn tone(freq: f64, dbfs: f64, n: u32, rate: u32) -> Vec<f32> {
    let amp = 10f64.powf(dbfs / 20.0) * std::f64::consts::SQRT_2;
    (0..n)
        .map(|i| {
            let t = f64::from(i) / f64::from(rate);
            (amp * (2.0 * std::f64::consts::PI * freq * t).sin()) as f32
        })
        .collect()
}

fn profile(channel: Channel) -> PhoneProfile {
    PhoneProfile {
        channel,
        noise: None,
    }
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// Level change (dB) of a tone through the narrowband channel, measured on the middle second of
/// two seconds so filter transients are left out.
fn narrowband_gain_db(freq: f64) -> f64 {
    let x = tone(freq, -10.0, 2 * TARGET_RATE, TARGET_RATE);
    let y = profile(Channel::Narrowband).apply(&x);
    assert_eq!(y.len(), x.len());
    let mid = 8_000..24_000;
    level_dbfs(&y[mid.clone()]) - level_dbfs(&x[mid])
}

#[test]
fn band_pass_keeps_1_khz_and_cuts_100_hz_and_6_khz() {
    let g1k = narrowband_gain_db(1_000.0);
    assert!(g1k.abs() < 0.5, "1 kHz changed by {g1k:.2} dB");
    let g100 = narrowband_gain_db(100.0);
    assert!(g100 < -20.0, "100 Hz only {g100:.1} dB");
    let g6k = narrowband_gain_db(6_000.0);
    assert!(g6k < -20.0, "6 kHz only {g6k:.1} dB");
    // The band edges sit near -3 dB, the middle of the band near 0 dB.
    let g500 = narrowband_gain_db(500.0);
    assert!(g500.abs() < 0.5, "500 Hz changed by {g500:.2} dB");
    let g300 = narrowband_gain_db(300.0);
    assert!((-4.5..-1.5).contains(&g300), "300 Hz at {g300:.2} dB");
}

#[test]
fn g711_round_trip_of_a_full_scale_sine_is_above_35_db_snr() {
    let x = tone(1_010.0, -3.0, NARROW_RATE, NARROW_RATE);
    let mut y = x.clone();
    mulaw_roundtrip(&mut y);
    let err: Vec<f32> = y.iter().zip(&x).map(|(a, b)| a - b).collect();
    let snr = level_dbfs(&x) - level_dbfs(&err);
    assert!(snr > 35.0, "SNR {snr:.1} dB");
}

#[test]
fn mulaw_codes_match_the_standard() {
    // Zero is 0xFF (positive zero) or 0x7F (negative zero), both decoding to 0.
    assert_eq!(mulaw_encode(0), 0xFF);
    assert_eq!(mulaw_decode(0xFF), 0);
    assert_eq!(mulaw_decode(0x7F), 0);
    // The largest code magnitude: 8031 on the 14-bit scale of G.711, times 4.
    assert_eq!(mulaw_encode(i16::MAX), 0x80);
    assert_eq!(mulaw_encode(i16::MIN), 0x00);
    assert_eq!(mulaw_decode(0x80), 32_124);
    assert_eq!(mulaw_decode(0x00), -32_124);
    // The first step above zero: 2 on the 14-bit scale.
    assert_eq!(mulaw_encode(8), 0xFE);
    assert_eq!(mulaw_decode(0xFE), 8);
    assert_eq!(mulaw_decode(0x7E), -8);
    // The first value of segment 1: 33 on the 14-bit scale.
    assert_eq!(mulaw_encode(132), 0xEF);
    assert_eq!(mulaw_decode(0xEF), 132);
    // The segment ends double from one segment to the next.
    for (lo, hi) in MULAW_SEGMENT_END.iter().zip(&MULAW_SEGMENT_END[1..]) {
        assert_eq!(*hi, 2 * lo + 1);
    }
    // Every code except negative zero survives decode and encode, and the positive codes fall
    // as the value rises.
    for code in 0..=255u8 {
        if code != 0x7F {
            assert_eq!(mulaw_encode(mulaw_decode(code)), code, "code {code:#04x}");
        }
    }
    for code in 0x80..0xFFu8 {
        assert!(mulaw_decode(code) > mulaw_decode(code + 1));
    }
}

#[test]
fn agc_raises_a_quiet_tone_toward_the_target() {
    let rate = NARROW_RATE;
    let mut x = tone(1_000.0, -40.0, 3 * rate, rate);
    agc(&mut x, rate);
    let tail = &x[x.len() - 4_000..];
    let level = level_dbfs(tail);
    assert!(
        (level - AGC_TARGET_DBFS).abs() < 0.5,
        "-40 dBFS tone ended at {level:.2} dBFS"
    );
}

#[test]
fn agc_gain_stays_within_its_limit() {
    let rate = NARROW_RATE;
    let mut x = tone(1_000.0, -47.0, 3 * rate, rate);
    agc(&mut x, rate);
    let level = level_dbfs(&x[x.len() - 4_000..]);
    let limit = -47.0 + AGC_MAX_GAIN_DB;
    assert!(level <= limit + 0.1, "{level:.2} dBFS above the limit");
    assert!(
        level > limit - 0.5,
        "{level:.2} dBFS, expected near {limit}"
    );
}

#[test]
fn agc_does_not_boost_silence_below_the_gate() {
    let rate = NARROW_RATE;
    let quiet = tone(1_000.0, -60.0, 2 * rate, rate);
    let mut y = quiet.clone();
    agc(&mut y, rate);
    assert_eq!(bits(&y), bits(&quiet));
    let mut zeros = vec![0.0f32; 1_000];
    agc(&mut zeros, rate);
    assert!(zeros.iter().all(|v| v.to_bits() == 0));
}

#[test]
fn agc_profile_levels_a_quiet_tone_at_16_khz() {
    let x = tone(1_000.0, -40.0, 3 * TARGET_RATE, TARGET_RATE);
    let y = profile(Channel::Agc).apply(&x);
    assert_eq!(y.len(), x.len());
    let level = level_dbfs(&y[y.len() - 8_000..]);
    assert!(
        (level - AGC_TARGET_DBFS).abs() < 1.0,
        "agc profile ended at {level:.2} dBFS"
    );
}

#[test]
fn phone_profile_keeps_a_tone_in_band_and_near_the_target() {
    let x = tone(1_000.0, -30.0, 3 * TARGET_RATE, TARGET_RATE);
    let y = profile(Channel::Phone).apply(&x);
    let level = level_dbfs(&y[y.len() - 8_000..]);
    assert!(
        (level - AGC_TARGET_DBFS).abs() < 1.0,
        "phone profile ended at {level:.2} dBFS"
    );
}

#[test]
fn noise_is_added_at_the_asked_snr() {
    for color in [NoiseColor::White, NoiseColor::Pink] {
        let clean = tone(440.0, -20.0, TARGET_RATE, TARGET_RATE);
        let mut noisy = clean.clone();
        add_noise(
            &mut noisy,
            Noise {
                snr_db: 15.0,
                color,
                seed: 7,
            },
        );
        let added: Vec<f32> = noisy.iter().zip(&clean).map(|(a, b)| a - b).collect();
        let snr = level_dbfs(&clean) - level_dbfs(&added);
        assert!((snr - 15.0).abs() < 0.05, "{color:?}: SNR {snr:.3} dB");
    }
    // Silence has no SNR: it stays silent.
    let mut silent = vec![0.0f32; 800];
    add_noise(
        &mut silent,
        Noise {
            snr_db: 10.0,
            color: NoiseColor::White,
            seed: DEFAULT_SEED,
        },
    );
    assert!(silent.iter().all(|v| v.to_bits() == 0));
}

#[test]
fn the_chain_is_deterministic_and_keeps_the_length() {
    let noisy_phone: PhoneProfile = "phone,noise=20,pink".parse().expect("valid profile");
    let other_seed: PhoneProfile = "phone,noise=20,pink,seed=9".parse().expect("valid profile");
    let x = tone(700.0, -25.0, TARGET_RATE, TARGET_RATE);
    for p in Channel::ALL.map(profile).into_iter().chain([noisy_phone]) {
        for n in [0usize, 1, 2, 3, 7, 160, 16_001] {
            let mut input = x.clone();
            input.resize(n, 0.0);
            let a = p.apply(&input);
            let b = p.apply(&input);
            assert_eq!(a.len(), input.len(), "{p} at {n} samples");
            assert_eq!(bits(&a), bits(&b), "{p} at {n} samples");
        }
    }
    assert_ne!(bits(&noisy_phone.apply(&x)), bits(&other_seed.apply(&x)));
    // `none` leaves the audio as it is.
    assert_eq!(bits(&PhoneProfile::default().apply(&x)), bits(&x));
}

#[test]
fn profiles_parse_and_print_back() {
    for text in [
        "none",
        "narrowband",
        "g711",
        "agc",
        "phone",
        "phone,noise=20",
        "narrowband,noise=12.5,pink,seed=3",
        "none,noise=30",
    ] {
        let p: PhoneProfile = text.parse().expect(text);
        assert_eq!(p.to_string(), text);
        assert_eq!(p.to_string().parse::<PhoneProfile>(), Ok(p));
    }
    let p: PhoneProfile = " Phone , noise=20 , white "
        .parse()
        .expect("loose spelling");
    assert_eq!(p.channel, Channel::Phone);
    assert_eq!(p.to_string(), "phone,noise=20");
    let alone: PhoneProfile = "noise=20".parse().expect("noise alone");
    assert_eq!(alone.channel, Channel::None);
    assert!(!alone.is_none());
    assert!(PhoneProfile::default().is_none());
    for bad in [
        "",
        "gsm",
        "phone,g711",
        "phone,noise=loud",
        "phone,noise=500",
        "phone,pink",
        "phone,seed=2",
        "phone,,noise=20",
    ] {
        assert!(bad.parse::<PhoneProfile>().is_err(), "'{bad}' parsed");
    }
    assert!(profile(Channel::Phone).describe().contains("G.711"));
}
