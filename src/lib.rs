use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
use flate2::{read::ZlibDecoder, write::ZlibEncoder, Compression};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_repr::{Deserialize_repr, Serialize_repr};
use std::io::{Read, Write};

type JsonMap = serde_json::Map<String, serde_json::Value>;

pub type Result<T, E = CompressionError> = std::result::Result<T, E>;

#[derive(Clone, Copy, Debug, Deserialize_repr, Serialize_repr, Eq, PartialEq)]
#[repr(u8)]
pub enum CompressionFormat {
    UnknownCompressionFormat = 0,
    None = 1,
    ZlibBase64V1 = 2,
}

#[derive(Clone, Copy, Debug, Deserialize_repr, Serialize_repr, Eq, PartialEq)]
#[repr(u16)]
pub enum QuantumProgramSerializationFormat {
    #[serde(other)]
    UnknownSerializationFormat = 0,
    QasmV1 = 1,
    QasmV2 = 2,
    QasmV3 = 3,
    QirV1 = 4,
    CirqCircuitJsonV1 = 5,
    PercevalCircuitJsonV1 = 6,
    PulserSequenceJsonV1 = 7,
    // 1000+ is the Aqora-custom range; values below are reserved for the spec.
    TketCircuitJsonV1 = 1000,
    HugrV1 = 1001,
    /// A kickmix circuit in kickmix's text format (`.kmx`, version 2), as is.
    KickmixKmxV2 = 1002,
    /// A kickmix circuit in kickmix's binary format (`.kmb`, version 2),
    /// base64-encoded: see [`Serialization::from_bytes`].
    KickmixKmbV2 = 1003,
}

#[derive(Clone, Copy, Debug, Deserialize_repr, Serialize_repr, Eq, PartialEq)]
#[repr(u8)]
pub enum QuantumNoiseModelSerializationFormat {
    #[serde(other)]
    UnknownSerializationFormat = 0,
    QiskitAerJsonV1 = 1,
}

#[derive(Clone, Copy, Debug, Deserialize_repr, Serialize_repr, Eq, PartialEq)]
#[repr(u16)]
pub enum QuantumProgramResultSerializationFormat {
    #[serde(other)]
    UnknownSerializationFormat = 0,
    CirqResultJsonV1 = 1,
    QiskitResultJsonV1 = 2,
    CudaqSampleResultJsonV1 = 3,
    MimiqQcsrJsonV1 = 4,
    // 1000+ is the Aqora-custom range; values below are reserved for the spec.
    PytketBackendResultJsonV1 = 1000,
    /// Quantinuum's labeled QIR results text schema (`HEADER\tschema_id\tlabeled`).
    QirLabeledResultV1 = 1001,
    /// Quantinuum's QSYS shot results (hugr `QsysResult`) as a JSON array.
    QsysResultJsonV1 = 1002,
    /// The shots of a kickmix simulation as JSON: each register's value
    /// before and after, and each shot's phase, as `kickmix sample` tabulates
    /// them.
    KickmixSampleResultJsonV1 = 1003,
    /// The check of kickmix circuits by a WebAssembly verifier, as JSON: the
    /// verifier's verdict and score, the shots run and how many failed, the
    /// first failures, and the tally that merges the checks of consecutive
    /// ranges of shots.
    KickmixFuzzResultJsonV1 = 1004,
}

#[derive(Clone, Copy, Debug, Deserialize_repr, Serialize_repr, Eq, PartialEq)]
#[repr(u16)]
pub enum WasmModuleSerializationFormat {
    #[serde(other)]
    UnknownSerializationFormat = 0,
    // 1000+ is the Aqora-custom range, as for the program and result formats.
    /// The WASM bytecode, base64-encoded.
    WasmV1 = 1000,
}

#[derive(Clone, Copy, Debug, Deserialize_repr, Serialize_repr, Eq, PartialEq)]
#[repr(u16)]
pub enum ModelDataSerializationFormat {
    #[serde(other)]
    UnknownSerializationFormat = 0,
    /// Bytes for the model's verifier to read, base64-encoded.
    BytesV1 = 1000,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Serialization<T> {
    pub compression_format: CompressionFormat,
    pub serialization_format: T,
    pub serialization: String,
}

#[derive(Debug)]
pub enum CompressionError {
    UnknownCompressionFormat(CompressionFormat),
    UnsupportedCompressionConversion {
        from: CompressionFormat,
        to: CompressionFormat,
    },
    Base64(base64::DecodeError),
    Io(std::io::Error),
    Utf8(std::string::FromUtf8Error),
}

impl std::fmt::Display for CompressionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownCompressionFormat(format) => {
                write!(f, "unknown compression format: {format:?}")
            }
            Self::UnsupportedCompressionConversion { from, to } => {
                write!(f, "unsupported compression conversion: {from:?} -> {to:?}")
            }
            Self::Base64(err) => write!(f, "invalid base64 payload: {err}"),
            Self::Io(err) => write!(f, "compression I/O error: {err}"),
            Self::Utf8(err) => write!(f, "decompressed payload is not valid UTF-8: {err}"),
        }
    }
}

impl std::error::Error for CompressionError {}

impl From<base64::DecodeError> for CompressionError {
    fn from(err: base64::DecodeError) -> Self {
        Self::Base64(err)
    }
}

impl From<std::io::Error> for CompressionError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<std::string::FromUtf8Error> for CompressionError {
    fn from(err: std::string::FromUtf8Error) -> Self {
        Self::Utf8(err)
    }
}

impl<T> Serialization<T> {
    #[inline]
    pub fn new(value: impl Into<String>, format: T) -> Self {
        Self {
            serialization_format: format,
            compression_format: CompressionFormat::None,
            serialization: value.into(),
        }
    }

    /// A binary payload, such as a kickmix `.kmb` circuit: `serialization`
    /// holds its bytes base64-encoded, uncompressed.
    #[inline]
    pub fn from_bytes(bytes: impl AsRef<[u8]>, format: T) -> Self {
        Self::new(BASE64.encode(bytes), format)
    }

    /// The bytes of a binary payload made by [`from_bytes`](Self::from_bytes),
    /// whatever its compression.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        match self.compression_format {
            CompressionFormat::None => Ok(BASE64.decode(&self.serialization)?),
            CompressionFormat::ZlibBase64V1 => {
                Ok(BASE64.decode(decompress_zlib_base64(&self.serialization)?)?)
            }
            CompressionFormat::UnknownCompressionFormat => Err(
                CompressionError::UnknownCompressionFormat(self.compression_format),
            ),
        }
    }

    pub fn to_compression(&self, compression: CompressionFormat) -> Result<Self>
    where
        T: Clone,
    {
        let Self {
            compression_format,
            serialization_format,
            serialization,
        } = self;

        let serialization = match (compression_format, compression) {
            (CompressionFormat::None, CompressionFormat::None)
            | (CompressionFormat::ZlibBase64V1, CompressionFormat::ZlibBase64V1) => {
                serialization.clone()
            }
            (CompressionFormat::None, CompressionFormat::ZlibBase64V1) => {
                compress_zlib_base64(serialization)?
            }
            (CompressionFormat::ZlibBase64V1, CompressionFormat::None) => {
                decompress_zlib_base64(serialization)?
            }
            (CompressionFormat::UnknownCompressionFormat, _)
            | (_, CompressionFormat::UnknownCompressionFormat) => {
                return Err(CompressionError::UnknownCompressionFormat(
                    CompressionFormat::UnknownCompressionFormat,
                ));
            }
        };

        Ok(Self {
            compression_format: compression,
            serialization_format: serialization_format.clone(),
            serialization,
        })
    }
}

pub type QuantumProgram = Serialization<QuantumProgramSerializationFormat>;
pub type QuantumNoiseModel = Serialization<QuantumNoiseModelSerializationFormat>;
pub type QuantumProgramResult = Serialization<QuantumProgramResultSerializationFormat>;
pub type WasmModule = Serialization<WasmModuleSerializationFormat>;
pub type ModelData = Serialization<ModelDataSerializationFormat>;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ClientData {
    pub user_agent: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct BackendData {
    pub name: String,
    pub version: Option<String>,
    pub options: Option<JsonMap>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct QuantumComputationModel {
    pub programs: Vec<QuantumProgram>,
    pub noise_model: Option<QuantumNoiseModel>,
    pub client: Option<ClientData>,
    pub backend: Option<BackendData>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wasm_module: Option<WasmModule>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<ModelData>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct QuantumComputationParameters {
    pub shots: u64,
    pub options: Option<JsonMap>,
}

fn compress_zlib_base64(data: &str) -> Result<String> {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(data.as_bytes())?;
    Ok(BASE64.encode(encoder.finish()?))
}

fn decompress_zlib_base64(data: &str) -> Result<String> {
    let compressed = BASE64.decode(data)?;
    let mut decoder = ZlibDecoder::new(compressed.as_slice());
    let mut decompressed = Vec::new();
    decoder.read_to_end(&mut decompressed)?;
    Ok(String::from_utf8(decompressed)?)
}

const MAX_JSON_NESTING_DEPTH: usize = 8;

/// Parse a JSON payload that may be wrapped in nested JSON string encodings
/// (like qio's `from_json_str`), e.g. into a `Serialization<u16>` when the
/// serialization format must tolerate discriminants unknown to this crate.
pub fn parse_json_str<T>(data: &str) -> Result<T, serde_json::Error>
where
    T: DeserializeOwned,
{
    let mut value = serde_json::from_str::<serde_json::Value>(data)?;
    for _ in 0..MAX_JSON_NESTING_DEPTH {
        match value.as_str() {
            Some(inner) => value = serde_json::from_str(inner)?,
            None => break,
        }
    }
    serde_json::from_value(value)
}

macro_rules! impl_json_helpers {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl $ty {
                pub fn from_json_str(data: &str) -> Result<Self, serde_json::Error> {
                    parse_json_str(data)
                }

                pub fn to_json_str(&self) -> Result<String, serde_json::Error> {
                    serde_json::to_string(self)
                }
            }
        )+
    };
}

impl_json_helpers!(
    QuantumProgram,
    QuantumNoiseModel,
    QuantumComputationModel,
    QuantumComputationParameters,
    QuantumProgramResult,
    WasmModule,
    ModelData,
);

#[cfg(test)]
mod tests {
    use super::*;

    type TestSerialization = Serialization<QuantumProgramSerializationFormat>;

    #[test]
    fn converts_between_none_and_zlib_base64() {
        let plain = TestSerialization {
            compression_format: CompressionFormat::None,
            serialization_format: QuantumProgramSerializationFormat::QasmV3,
            serialization: "OPENQASM 3.0;".to_string(),
        };

        let compressed = plain
            .clone()
            .to_compression(CompressionFormat::ZlibBase64V1)
            .unwrap();
        assert_eq!(
            compressed.compression_format,
            CompressionFormat::ZlibBase64V1
        );
        assert_ne!(compressed.serialization, plain.serialization);

        let decompressed = compressed.to_compression(CompressionFormat::None).unwrap();
        assert_eq!(decompressed, plain);
    }

    #[test]
    fn converts_tket_circuit_between_none_and_zlib_base64() {
        let plain = TestSerialization {
            compression_format: CompressionFormat::None,
            serialization_format: QuantumProgramSerializationFormat::TketCircuitJsonV1,
            serialization: r#"{"bits":[],"qubits":[],"commands":[]}"#.to_string(),
        };

        let compressed = plain
            .clone()
            .to_compression(CompressionFormat::ZlibBase64V1)
            .unwrap();
        let decompressed = compressed.to_compression(CompressionFormat::None).unwrap();
        assert_eq!(decompressed, plain);
    }

    #[test]
    fn serializes_new_format_discriminants() {
        // These discriminants are an append-only wire contract; lock them.
        assert_eq!(
            serde_json::to_string(&QuantumProgramSerializationFormat::QirV1).unwrap(),
            "4"
        );
        assert_eq!(
            serde_json::to_string(&QuantumProgramSerializationFormat::TketCircuitJsonV1).unwrap(),
            "1000"
        );
        assert_eq!(
            serde_json::to_string(&QuantumProgramSerializationFormat::HugrV1).unwrap(),
            "1001"
        );
        assert_eq!(
            serde_json::to_string(&QuantumProgramResultSerializationFormat::MimiqQcsrJsonV1)
                .unwrap(),
            "4"
        );
        assert_eq!(
            serde_json::to_string(
                &QuantumProgramResultSerializationFormat::PytketBackendResultJsonV1
            )
            .unwrap(),
            "1000"
        );
        assert_eq!(
            serde_json::to_string(&QuantumProgramResultSerializationFormat::QirLabeledResultV1)
                .unwrap(),
            "1001"
        );
        assert_eq!(
            serde_json::to_string(&QuantumProgramResultSerializationFormat::QsysResultJsonV1)
                .unwrap(),
            "1002"
        );
        assert_eq!(
            serde_json::to_string(&WasmModuleSerializationFormat::WasmV1).unwrap(),
            "1000"
        );
        assert_eq!(
            serde_json::to_string(&ModelDataSerializationFormat::BytesV1).unwrap(),
            "1000"
        );
        assert_eq!(
            serde_json::to_string(&QuantumProgramSerializationFormat::KickmixKmxV2).unwrap(),
            "1002"
        );
        assert_eq!(
            serde_json::to_string(&QuantumProgramSerializationFormat::KickmixKmbV2).unwrap(),
            "1003"
        );
        assert_eq!(
            serde_json::to_string(
                &QuantumProgramResultSerializationFormat::KickmixSampleResultJsonV1
            )
            .unwrap(),
            "1003"
        );
        assert_eq!(
            serde_json::to_string(
                &QuantumProgramResultSerializationFormat::KickmixFuzzResultJsonV1
            )
            .unwrap(),
            "1004"
        );
    }

    /// The start of every `.kmb` file: its magic bytes, then version 2.
    const KMB_HEAD: [u8; 20] = [
        0xd7, 0x50, 0xc7, 0xd5, 0xc3, 0x29, 0xd3, 0x26, 0xe3, 0xcc, 0x9f, 0x68, 0x34, 0xf2, 0xb8,
        0xbf, 0x02, 0x00, 0x00, 0x00,
    ];

    #[test]
    fn round_trips_kickmix_text_circuit() {
        let kmx = "CCX q0 q1 q2\nCX q0 q1\nX q0\n";
        let plain = QuantumProgram::new(kmx, QuantumProgramSerializationFormat::KickmixKmxV2);
        let compressed = plain
            .to_compression(CompressionFormat::ZlibBase64V1)
            .unwrap();
        let json = compressed.to_json_str().unwrap();
        let parsed = QuantumProgram::from_json_str(&json).unwrap();
        assert_eq!(
            parsed.serialization_format,
            QuantumProgramSerializationFormat::KickmixKmxV2
        );
        assert_eq!(
            parsed
                .to_compression(CompressionFormat::None)
                .unwrap()
                .serialization,
            kmx
        );
    }

    #[test]
    fn round_trips_kickmix_binary_circuit() {
        let plain =
            QuantumProgram::from_bytes(KMB_HEAD, QuantumProgramSerializationFormat::KickmixKmbV2);
        assert_eq!(plain.compression_format, CompressionFormat::None);
        assert_eq!(plain.to_bytes().unwrap(), KMB_HEAD);

        let compressed = plain
            .to_compression(CompressionFormat::ZlibBase64V1)
            .unwrap();
        let parsed = QuantumProgram::from_json_str(&compressed.to_json_str().unwrap()).unwrap();
        assert_eq!(
            parsed.serialization_format,
            QuantumProgramSerializationFormat::KickmixKmbV2
        );
        assert_eq!(parsed.to_bytes().unwrap(), KMB_HEAD);
    }

    #[test]
    fn to_bytes_rejects_what_is_not_base64() {
        let text = QuantumProgram::new(
            "CCX q0 q1 q2",
            QuantumProgramSerializationFormat::KickmixKmxV2,
        );
        assert!(matches!(text.to_bytes(), Err(CompressionError::Base64(_))));
    }

    fn model(wasm_module: Option<WasmModule>, data: Option<ModelData>) -> QuantumComputationModel {
        QuantumComputationModel {
            programs: vec![QuantumProgram::new(
                "OPENQASM 3.0;",
                QuantumProgramSerializationFormat::QasmV3,
            )],
            noise_model: None,
            client: None,
            backend: None,
            wasm_module,
            data,
        }
    }

    #[test]
    fn omits_absent_wasm_module_and_data() {
        let json = model(None, None).to_json_str().unwrap();
        assert!(!json.contains("wasm_module"));
        assert!(!json.contains("data"));
        assert_eq!(
            QuantumComputationModel::from_json_str(&json).unwrap(),
            model(None, None)
        );
    }

    #[test]
    fn round_trips_wasm_module() {
        let wasm_module = WasmModule::new("AGFzbQEAAAA=", WasmModuleSerializationFormat::WasmV1)
            .to_compression(CompressionFormat::ZlibBase64V1)
            .unwrap();
        let with_module = model(Some(wasm_module), None);
        let parsed =
            QuantumComputationModel::from_json_str(&with_module.to_json_str().unwrap()).unwrap();
        assert_eq!(parsed, with_module);
        assert_eq!(
            parsed
                .wasm_module
                .unwrap()
                .to_compression(CompressionFormat::None)
                .unwrap()
                .serialization,
            "AGFzbQEAAAA="
        );
    }

    #[test]
    fn round_trips_data() {
        let data = ModelData::new("UEsDBA==", ModelDataSerializationFormat::BytesV1)
            .to_compression(CompressionFormat::ZlibBase64V1)
            .unwrap();
        let with_data = model(None, Some(data));
        let parsed =
            QuantumComputationModel::from_json_str(&with_data.to_json_str().unwrap()).unwrap();
        assert_eq!(parsed, with_data);
        assert_eq!(
            parsed
                .data
                .unwrap()
                .to_compression(CompressionFormat::None)
                .unwrap()
                .serialization,
            "UEsDBA=="
        );
    }

    #[test]
    fn rejects_unknown_compression_format() {
        let plain = TestSerialization {
            compression_format: CompressionFormat::None,
            serialization_format: QuantumProgramSerializationFormat::QasmV3,
            serialization: "OPENQASM 3.0;".to_string(),
        };

        assert!(matches!(
            plain.to_compression(CompressionFormat::UnknownCompressionFormat),
            Err(CompressionError::UnknownCompressionFormat(_)),
        ));
    }

    #[test]
    fn unknown_program_format_falls_back_to_unknown() {
        let json = r#"{
            "programs": [
                {"compression_format": 1, "serialization_format": 3, "serialization": "OPENQASM 3.0;"},
                {"compression_format": 1, "serialization_format": 8, "serialization": "future"}
            ],
            "noise_model": null,
            "client": null,
            "backend": null
        }"#;

        let parsed = QuantumComputationModel::from_json_str(json).unwrap();
        assert_eq!(
            parsed.programs[1].serialization_format,
            QuantumProgramSerializationFormat::UnknownSerializationFormat
        );
    }

    #[test]
    fn unknown_discriminants_deserialize_to_unknown() {
        assert_eq!(
            serde_json::from_str::<QuantumNoiseModelSerializationFormat>("200").unwrap(),
            QuantumNoiseModelSerializationFormat::UnknownSerializationFormat
        );
        assert_eq!(
            serde_json::from_str::<QuantumProgramResultSerializationFormat>("999").unwrap(),
            QuantumProgramResultSerializationFormat::UnknownSerializationFormat
        );
        assert_eq!(
            serde_json::from_str::<WasmModuleSerializationFormat>("1001").unwrap(),
            WasmModuleSerializationFormat::UnknownSerializationFormat
        );
        assert_eq!(
            serde_json::from_str::<ModelDataSerializationFormat>("1001").unwrap(),
            ModelDataSerializationFormat::UnknownSerializationFormat
        );
        // I believe compression may stay strict
        assert!(serde_json::from_str::<CompressionFormat>("3").is_err());
    }
}
