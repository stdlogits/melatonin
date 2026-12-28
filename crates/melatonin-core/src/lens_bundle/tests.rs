use safetensors::tensor::TensorView;

use super::*;

const L: usize = 3;
const D: usize = 4;

struct Bundle {
    tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    metadata: HashMap<String, String>,
}

fn identities(n: usize) -> Vec<f32> {
    let mut out = vec![0.0; n * D * D];
    for p in 0..n {
        (0..D).for_each(|i| out[p * D * D + i * D + i] = 1.0);
    }
    out
}

impl Bundle {
    fn new() -> Self {
        let mut tensors = BTreeMap::new();
        for name in REQUIRED {
            let n = if name == "cov_in" { L + 1 } else { L };
            let data = if name.starts_with('H') {
                vec![0.0; n * D * D]
            } else {
                identities(n)
            };
            tensors.insert(name.to_string(), (vec![n, D, D], data));
        }
        let meta = r#"{"format":"stdlogits.lens.v1","target_layer":null,"d_model":4,
            "split_half":{"R_mid":[0.5,null]},"extra":{"final_norm_centred":false}}"#;
        let metadata = HashMap::from([
            ("format".to_string(), LENS_BUNDLE_FORMAT.to_string()),
            ("meta".to_string(), meta.to_string()),
        ]);
        Self { tensors, metadata }
    }

    fn with(mut self, name: &str, shape: &[usize], data: Vec<f32>) -> Self {
        self.tensors
            .insert(name.to_string(), (shape.to_vec(), data));
        self
    }

    fn meta(mut self, meta: &str) -> Self {
        self.metadata.insert("meta".to_string(), meta.to_string());
        self
    }

    fn bytes(&self) -> Vec<u8> {
        let raw: Vec<(&String, &Vec<usize>, Vec<u8>)> = self
            .tensors
            .iter()
            .map(|(k, (s, v))| (k, s, v.iter().flat_map(|x| x.to_le_bytes()).collect()))
            .collect();
        let views = raw.iter().map(|(k, s, b)| {
            let view = TensorView::new(Dtype::F32, (*s).clone(), b).unwrap();
            (k.as_str(), view)
        });
        safetensors::serialize(views, Some(self.metadata.clone())).unwrap()
    }

    fn parse(&self) -> Result<LensBundle> {
        LensBundle::from_bytes(self.bytes())
    }

    fn error(&self) -> String {
        match self.parse() {
            Ok(_) => panic!("bundle was accepted"),
            Err(e) => e.to_string(),
        }
    }
}

#[test]
fn parses_with_rslens_defaults() {
    let b = Bundle::new().parse().unwrap();
    assert_eq!((b.n_layers(), b.d_model()), (L, D));
    let m = b.meta();
    assert_eq!((m.rules.as_str(), m.kind.as_str()), ("relp", "RS"));
    assert_eq!((m.skip_first, m.n_docs, m.n_layers), (16, 0, 0));
    assert_eq!(m.doc_weighting, "positions");
    assert_eq!(m.target_layer, None);
    assert!(m.split_half["R_mid"][1].is_nan());
}

#[test]
fn refuses_by_name() {
    let mut wrong = Bundle::new();
    wrong
        .metadata
        .insert("format".into(), "stdlogits.lens.v2".into());
    assert!(wrong.error().contains("stdlogits.lens.v2"));

    let inner = Bundle::new().meta(r#"{"format":"other"}"#);
    assert!(inner.error().contains("inner metadata format 'other'"));

    let mut none = Bundle::new();
    none.metadata.clear();
    assert!(none.error().contains("missing metadata"));

    let mut missing = Bundle::new();
    missing.tensors.remove("HS_out_in");
    assert!(missing.error().contains("HS_out_in"));

    let basis = Bundle::new().with("basis", &[D, D], identities(1));
    assert!(basis.error().contains("basis"));

    let attn = Bundle::new().with("R_attn", &[L, D, D], identities(L));
    assert!(attn.error().contains("BAR"));
    let bar = Bundle::new().meta(r#"{"format":"stdlogits.lens.v1","extra":{"is_bar":true}}"#);
    assert!(bar.error().contains("BAR"));

    let shape = Bundle::new().with("R_out", &[L - 1, D, D], identities(L - 1));
    assert!(shape.error().contains("R_out must be [3, 4, 4]"));
    let cov = Bundle::new().with("cov_in", &[L, D, D], identities(L));
    assert!(cov.error().contains("cov_in"));
    let gamma = Bundle::new().with("gamma_mid", &[L, D + 1], vec![1.0; L * (D + 1)]);
    assert!(gamma.error().contains("gamma_mid"));
    let half = Bundle::new().with("HR_in_out", &[1, D, D], identities(1));
    assert!(half.error().contains("HR_in_in"));
    let meta = Bundle::new().meta(r#"{"format":"stdlogits.lens.v1","n_layers":7}"#);
    assert!(meta.error().contains("n_layers is 7"));

    assert!(LensBundle::from_bytes(b"not a bundle".to_vec()).is_err());
    let mut truncated = Bundle::new().bytes();
    truncated.truncate(truncated.len() - 4);
    assert!(LensBundle::from_bytes(truncated).is_err());
}

#[test]
fn refuses_to_return_a_silently_wrong_matrix() {
    let mut data = identities(L);
    data[0] = f32::NAN;
    let b = Bundle::new()
        .with("R_mid", &[L, D, D], data)
        .parse()
        .unwrap();
    assert!(b.r_write(LensPoint::Mid, 0).is_err());
    assert!(b.r_write(LensPoint::Mid, 1).is_ok());

    let b = Bundle::new().parse().unwrap();
    assert!(b.r_write(LensPoint::Out, L).is_err());
    assert!(b.matrix(LensKind::RRead, LensPoint::Out, 0, None).is_err());
    assert!(b.r_read(LensPoint::Out, 0, &[1.0; 3]).is_err());
    // Without `R_in`, block 0's input has no R-lens, but later blocks borrow `out[l - 1]`.
    assert!(b.r_write(LensPoint::In, 0).is_err());
    assert!(b.r_write(LensPoint::In, 1).is_ok());
}

#[test]
fn identity_lens_with_no_noise_is_left_alone() {
    let b = Bundle::new().parse().unwrap();
    let identity = identities(1);
    assert_eq!(b.r_write(LensPoint::Mid, 2).unwrap(), identity);
    assert_eq!(b.s_read(LensPoint::In, 0).unwrap(), identity);
}

#[test]
fn lens_matrix_transposes_only_the_s_lens() {
    let mut data = identities(L);
    data[1] = 2.0;
    let b = Bundle::new()
        .with("S_mid", &[L, D, D], data.clone())
        .with("R_mid", &[L, D, D], data)
        .parse()
        .unwrap();
    let r = b.lens_matrix_data(LensKind::RWrite, LensPoint::Mid, 0, None);
    let s = b.lens_matrix_data(LensKind::SRead, LensPoint::Mid, 0, None);
    assert_eq!((r.unwrap()[1], s.unwrap()[D]), (2.0, 2.0));
}

#[test]
fn vocab_gram_is_centred_over_tokens() {
    let w: Vec<f32> = (0..600 * D)
        .map(|i| ((i * 37) % 101) as f32 / 101.0)
        .collect();
    let scale = vec![2.0, 1.0, 0.5, 3.0];
    let kept: Vec<u32> = (0..600).step_by(2).collect();
    let got = VocabGram::new(D, Some(scale.clone()), true)
        .unwrap()
        .of(&w, Some(&kept))
        .unwrap();
    let rows: Vec<Vec<f64>> = kept
        .iter()
        .map(|&t| {
            let mut r: Vec<f64> = (0..D)
                .map(|i| f64::from(w[t as usize * D + i]) * scale[i])
                .collect();
            let mean = r.iter().sum::<f64>() / D as f64;
            r.iter_mut().for_each(|x| *x -= mean);
            r
        })
        .collect();
    let n = rows.len() as f64;
    let mean: Vec<f64> = (0..D)
        .map(|i| rows.iter().map(|r| r[i]).sum::<f64>() / n)
        .collect();
    for i in 0..D {
        for j in 0..D {
            let want: f64 = rows
                .iter()
                .map(|r| (r[i] - mean[i]) * (r[j] - mean[j]))
                .sum();
            assert!((got[i * D + j] - want).abs() < 1e-9);
        }
    }
}
