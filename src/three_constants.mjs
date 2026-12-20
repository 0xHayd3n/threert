// r169 public constants not already supplied by the scene or renderer modules.
export const REVISION = '169';
export const MOUSE = { LEFT:0, MIDDLE:1, RIGHT:2, ROTATE:0, DOLLY:1, PAN:2 };
export const TOUCH = { ROTATE:0, PAN:1, DOLLY_PAN:2, DOLLY_ROTATE:3 };
export const AddEquation = 100, SubtractEquation = 101, ReverseSubtractEquation = 102, MinEquation = 103, MaxEquation = 104;
export const ZeroFactor = 200, OneFactor = 201, SrcColorFactor = 202, OneMinusSrcColorFactor = 203,
  SrcAlphaFactor = 204, OneMinusSrcAlphaFactor = 205, DstAlphaFactor = 206, OneMinusDstAlphaFactor = 207,
  DstColorFactor = 208, OneMinusDstColorFactor = 209, SrcAlphaSaturateFactor = 210,
  ConstantColorFactor = 211, OneMinusConstantColorFactor = 212, ConstantAlphaFactor = 213, OneMinusConstantAlphaFactor = 214;
export const CullFaceNone = 0, CullFaceBack = 1, CullFaceFront = 2, CullFaceFrontBack = 3;
export const EqualDepth = 4, GreaterDepth = 6, NotEqualDepth = 7;
export const NeverCompare = 512, LessCompare = 513, EqualCompare = 514, LessEqualCompare = 515,
  GreaterCompare = 516, NotEqualCompare = 517, GreaterEqualCompare = 518, AlwaysCompare = 519;
export const NeverStencilFunc = 512, LessStencilFunc = 513, EqualStencilFunc = 514, LessEqualStencilFunc = 515,
  GreaterStencilFunc = 516, NotEqualStencilFunc = 517, GreaterEqualStencilFunc = 518;
export const IncrementStencilOp = 7682, DecrementStencilOp = 7683, InvertStencilOp = 5386,
  IncrementWrapStencilOp = 34055, DecrementWrapStencilOp = 34056;

export const NoColorSpace = '', SRGBColorSpace = 'srgb', LinearSRGBColorSpace = 'srgb-linear',
  DisplayP3ColorSpace = 'display-p3', LinearDisplayP3ColorSpace = 'display-p3-linear';
export const LinearTransfer = 'linear', SRGBTransfer = 'srgb', Rec709Primaries = 'rec709', P3Primaries = 'p3';
export const UVMapping = 300, CubeReflectionMapping = 301, CubeRefractionMapping = 302,
  EquirectangularReflectionMapping = 303, EquirectangularRefractionMapping = 304, CubeUVReflectionMapping = 306;
export const NearestMipmapNearestFilter = 1004, NearestMipMapNearestFilter = 1004,
  NearestMipmapLinearFilter = 1005, NearestMipMapLinearFilter = 1005,
  LinearMipmapNearestFilter = 1007, LinearMipMapNearestFilter = 1007, LinearMipMapLinearFilter = 1008;
export const MultiplyOperation = 0, MixOperation = 1, AddOperation = 2;
export const BasicDepthPacking = 3200, RGBADepthPacking = 3201, RGBDepthPacking = 3202, RGDepthPacking = 3203;
export const TangentSpaceNormalMap = 0, ObjectSpaceNormalMap = 1;
export const BasicShadowMap = 0, PCFShadowMap = 1, PCFSoftShadowMap = 2, VSMShadowMap = 3;
export const CustomToneMapping = 5, NeutralToneMapping = 7;

export const ByteType = 1010, ShortType = 1011, UnsignedShortType = 1012, IntType = 1013, UnsignedIntType = 1014,
  UnsignedShort4444Type = 1017, UnsignedShort5551Type = 1018, UnsignedInt248Type = 1020, UnsignedInt5999Type = 35902;
export const AlphaFormat = 1021, RGBFormat = 1022, LuminanceFormat = 1024, LuminanceAlphaFormat = 1025,
  RedIntegerFormat = 1029, RGFormat = 1030, RGIntegerFormat = 1031, RGBIntegerFormat = 1032, RGBAIntegerFormat = 1033;
export const RGB_S3TC_DXT1_Format = 33776, RGBA_S3TC_DXT1_Format = 33777,
  RGBA_S3TC_DXT3_Format = 33778, RGBA_S3TC_DXT5_Format = 33779;
export const RGB_PVRTC_4BPPV1_Format = 35840, RGB_PVRTC_2BPPV1_Format = 35841,
  RGBA_PVRTC_4BPPV1_Format = 35842, RGBA_PVRTC_2BPPV1_Format = 35843;
export const RGB_ETC1_Format = 36196, RGB_ETC2_Format = 37492, RGBA_ETC2_EAC_Format = 37496;
export const RGBA_ASTC_4x4_Format = 37808, RGBA_ASTC_5x4_Format = 37809, RGBA_ASTC_5x5_Format = 37810,
  RGBA_ASTC_6x5_Format = 37811, RGBA_ASTC_6x6_Format = 37812, RGBA_ASTC_8x5_Format = 37813,
  RGBA_ASTC_8x6_Format = 37814, RGBA_ASTC_8x8_Format = 37815, RGBA_ASTC_10x5_Format = 37816,
  RGBA_ASTC_10x6_Format = 37817, RGBA_ASTC_10x8_Format = 37818, RGBA_ASTC_10x10_Format = 37819,
  RGBA_ASTC_12x10_Format = 37820, RGBA_ASTC_12x12_Format = 37821;
export const RGBA_BPTC_Format = 36492, RGB_BPTC_SIGNED_Format = 36494, RGB_BPTC_UNSIGNED_Format = 36495,
  RED_RGTC1_Format = 36283, SIGNED_RED_RGTC1_Format = 36284, RED_GREEN_RGTC2_Format = 36285, SIGNED_RED_GREEN_RGTC2_Format = 36286;

export const StaticDrawUsage = 35044, DynamicDrawUsage = 35048, StreamDrawUsage = 35040,
  StaticReadUsage = 35045, DynamicReadUsage = 35049, StreamReadUsage = 35041,
  StaticCopyUsage = 35046, DynamicCopyUsage = 35050, StreamCopyUsage = 35042;
export const TrianglesDrawMode = 0, TriangleStripDrawMode = 1, TriangleFanDrawMode = 2;
export const GLSL1 = '100', GLSL3 = '300 es', WebGLCoordinateSystem = 2000, WebGPUCoordinateSystem = 2001;
export const AttachedBindMode = 'attached', DetachedBindMode = 'detached';
export const LoopOnce = 2200, LoopRepeat = 2201, LoopPingPong = 2202;
export const InterpolateDiscrete = 2300, InterpolateLinear = 2301, InterpolateSmooth = 2302;
export const ZeroCurvatureEnding = 2400, ZeroSlopeEnding = 2401, WrapAroundEnding = 2402;
export const NormalAnimationBlendMode = 2500, AdditiveAnimationBlendMode = 2501;
