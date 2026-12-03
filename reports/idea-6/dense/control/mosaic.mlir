module @flex_attention_fwd attributes {stable_mosaic.version = 20 : i64} {
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: i32, %arg1: i32, %arg2: memref<64xi8, #tpu.memory_space<smem>>, %arg3: memref<64xi8, #tpu.memory_space<smem>>, %arg4: memref<64xi8, #tpu.memory_space<smem>>, %arg5: memref<64x2xi8, #tpu.memory_space<smem>>, %arg6: memref<64xi8, #tpu.memory_space<smem>>, %arg7: memref<64xi8, #tpu.memory_space<smem>>, %arg8: memref<1x1x512x128xbf16, #tpu.memory_space<vmem>>, %arg9: memref<1x1x2048x128xbf16, #tpu.memory_space<vmem>>, %arg10: memref<1x1x2048x128xbf16, #tpu.memory_space<vmem>>, %arg11: memref<1x1x512x128xbf16, #tpu.memory_space<vmem>>, %arg12: memref<1x1x512xf32, #tpu.memory_space<vmem>>, %arg13: memref<1x1x512xf32, #tpu.memory_space<vmem>>, %arg14: memref<1x1x512x128xf32, #tpu.memory_space<vmem>>):
    %0 = "stable_mosaic.arith.index_cast"(%arg1) : (i32) -> index
    %1 = "stable_mosaic.memref.load"(%arg3, %0) : (memref<64xi8, #tpu.memory_space<smem>>, index) -> i8
    %2 = "stable_mosaic.arith.extsi"(%1) : (i8) -> i32
    %3 = "stable_mosaic.arith.index_cast"(%arg1) : (i32) -> index
    %4 = "stable_mosaic.memref.load"(%arg4, %3) : (memref<64xi8, #tpu.memory_space<smem>>, index) -> i8
    %5 = "stable_mosaic.arith.extsi"(%4) : (i8) -> i32
    %6 = "stable_mosaic.arith.index_cast"(%arg1) : (i32) -> index
    %7 = "stable_mosaic.memref.load"(%arg6, %6) : (memref<64xi8, #tpu.memory_space<smem>>, index) -> i8
    %8 = "stable_mosaic.arith.extsi"(%7) : (i8) -> i32
    %9 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %10 = "stable_mosaic.arith.cmpi"(%8, %9) {predicate = 1 : i64} : (i32, i32) -> i1
    %11 = "stable_mosaic.arith.index_cast"(%arg1) : (i32) -> index
    %12 = "stable_mosaic.memref.load"(%arg7, %11) : (memref<64xi8, #tpu.memory_space<smem>>, index) -> i8
    %13 = "stable_mosaic.arith.extsi"(%12) : (i8) -> i32
    %14 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %15 = "stable_mosaic.arith.cmpi"(%13, %14) {predicate = 1 : i64} : (i32, i32) -> i1
    %16 = "stable_mosaic.arith.extui"(%10) : (i1) -> i32
    %17 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %18 = "stable_mosaic.arith.cmpi"(%16, %17) {predicate = 1 : i64} : (i32, i32) -> i1
    "stable_mosaic.scf.if"(%18) ({
      %50 = "stable_mosaic.arith.constant"() {value = 0xFF800000 : f32} : () -> f32
      %51 = "stable_mosaic.vector.broadcast"(%50) : (f32) -> vector<512xf32>
      %52 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %53 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %54 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %55 = "stable_mosaic.vector.load"(%arg12, %52, %53, %54) : (memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> vector<1x1x512xf32>
      %56 = "stable_mosaic.vector.shape_cast"(%55) : (vector<1x1x512xf32>) -> vector<512xf32>
      %57 = "stable_mosaic.vector.shape_cast"(%51) : (vector<512xf32>) -> vector<1x1x512xf32>
      "stable_mosaic.tpu.vector_store"(%57, %arg12, %52, %53, %54) {add = false, operandSegmentSizes = array<i32: 1, 1, 3, 0>, strides = array<i32>} : (vector<1x1x512xf32>, memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> ()
      %58 = "stable_mosaic.arith.constant"() {value = 0.000000e+00 : f32} : () -> f32
      %59 = "stable_mosaic.vector.broadcast"(%58) : (f32) -> vector<512xf32>
      %60 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %61 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %62 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %63 = "stable_mosaic.vector.load"(%arg13, %60, %61, %62) : (memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> vector<1x1x512xf32>
      %64 = "stable_mosaic.vector.shape_cast"(%63) : (vector<1x1x512xf32>) -> vector<512xf32>
      %65 = "stable_mosaic.vector.shape_cast"(%59) : (vector<512xf32>) -> vector<1x1x512xf32>
      "stable_mosaic.tpu.vector_store"(%65, %arg13, %60, %61, %62) {add = false, operandSegmentSizes = array<i32: 1, 1, 3, 0>, strides = array<i32>} : (vector<1x1x512xf32>, memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> ()
      %66 = "stable_mosaic.arith.constant"() {value = 0.000000e+00 : f32} : () -> f32
      %67 = "stable_mosaic.vector.broadcast"(%66) : (f32) -> vector<512x128xf32>
      %68 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %69 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %70 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %71 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %72 = "stable_mosaic.vector.load"(%arg14, %68, %69, %70, %71) : (memref<1x1x512x128xf32, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x512x128xf32>
      %73 = "stable_mosaic.vector.shape_cast"(%72) : (vector<1x1x512x128xf32>) -> vector<512x128xf32>
      %74 = "stable_mosaic.vector.shape_cast"(%67) : (vector<512x128xf32>) -> vector<1x1x512x128xf32>
      "stable_mosaic.tpu.vector_store"(%74, %arg14, %68, %69, %70, %71) {add = false, operandSegmentSizes = array<i32: 1, 1, 4, 0>, strides = array<i32>} : (vector<1x1x512x128xf32>, memref<1x1x512x128xf32, #tpu.memory_space<vmem>>, index, index, index, index) -> ()
      "stable_mosaic.scf.yield"() : () -> ()
    }, {
      "stable_mosaic.scf.yield"() : () -> ()
    }) : (i1) -> ()
    %19 = "stable_mosaic.arith.index_cast"(%arg1) : (i32) -> index
    %20 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %21 = "stable_mosaic.memref.load"(%arg5, %19, %20) : (memref<64x2xi8, #tpu.memory_space<smem>>, index, index) -> i8
    %22 = "stable_mosaic.arith.extsi"(%21) : (i8) -> i32
    %23 = "stable_mosaic.arith.constant"() {value = 2 : i32} : () -> i32
    %24 = "stable_mosaic.arith.cmpi"(%22, %23) {predicate = 0 : i64} : (i32, i32) -> i1
    %25 = "stable_mosaic.arith.extui"(%24) : (i1) -> i32
    %26 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %27 = "stable_mosaic.arith.cmpi"(%25, %26) {predicate = 1 : i64} : (i32, i32) -> i1
    "stable_mosaic.scf.if"(%27) ({
      %50 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %51 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %52 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %53 = "stable_mosaic.vector.load"(%arg12, %50, %51, %52) : (memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> vector<1x1x512xf32>
      %54 = "stable_mosaic.vector.shape_cast"(%53) : (vector<1x1x512xf32>) -> vector<512xf32>
      %55 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %56 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %57 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %58 = "stable_mosaic.vector.load"(%arg13, %55, %56, %57) : (memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> vector<1x1x512xf32>
      %59 = "stable_mosaic.vector.shape_cast"(%58) : (vector<1x1x512xf32>) -> vector<512xf32>
      %60 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %61 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %62 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %63 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %64 = "stable_mosaic.vector.load"(%arg14, %60, %61, %62, %63) : (memref<1x1x512x128xf32, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x512x128xf32>
      %65 = "stable_mosaic.vector.shape_cast"(%64) : (vector<1x1x512x128xf32>) -> vector<512x128xf32>
      %66 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %67 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %68 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %69 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %70 = "stable_mosaic.vector.load"(%arg8, %66, %67, %68, %69) : (memref<1x1x512x128xbf16, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x512x128xbf16>
      %71 = "stable_mosaic.vector.shape_cast"(%70) : (vector<1x1x512x128xbf16>) -> vector<512x128xbf16>
      %72 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %73 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %74 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %75 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %76 = "stable_mosaic.vector.load"(%arg9, %72, %73, %74, %75) : (memref<1x1x2048x128xbf16, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x1024x128xbf16>
      %77 = "stable_mosaic.vector.shape_cast"(%76) : (vector<1x1x1024x128xbf16>) -> vector<1024x128xbf16>
      %78 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<512x1024xf32>} : () -> vector<512x1024xf32>
      %79 = "stable_mosaic.tpu.matmul"(%71, %77, %78) {dimension_numbers = #tpu.dot_dimension_numbers<[1], [1], [0], [0], [0, 0, 1, 0], [], []>, transpose_lhs = false, transpose_lhs_hint = false, transpose_rhs = false} : (vector<512x128xbf16>, vector<1024x128xbf16>, vector<512x1024xf32>) -> vector<512x1024xf32>
      %80 = "stable_mosaic.arith.constant"() {value = 0.0883883461 : f32} : () -> f32
      %81 = "stable_mosaic.vector.broadcast"(%80) : (f32) -> vector<512x1024xf32>
      %82 = "stable_mosaic.arith.mulf"(%79, %81) {fastmath = #arith.fastmath<none>} : (vector<512x1024xf32>, vector<512x1024xf32>) -> vector<512x1024xf32>
      %83 = "stable_mosaic.arith.constant"() {value = dense<0xFF800000> : vector<512xf32>} : () -> vector<512xf32>
      %84 = "stable_mosaic.vector.multi_reduction"(%82, %83) {fastmath = #arith.fastmath<none>, kind = #vector.kind<maximumf>, reduction_dims = array<i64: 1>} : (vector<512x1024xf32>, vector<512xf32>) -> vector<512xf32>
      %85 = "stable_mosaic.arith.maximumf"(%54, %84) {fastmath = #arith.fastmath<none>} : (vector<512xf32>, vector<512xf32>) -> vector<512xf32>
      %86 = "stable_mosaic.vector.shape_cast"(%85) : (vector<512xf32>) -> vector<512x1xf32>
      %87 = "stable_mosaic.vector.broadcast"(%86) : (vector<512x1xf32>) -> vector<512x1024xf32>
      %88 = "stable_mosaic.arith.subf"(%82, %87) {fastmath = #arith.fastmath<none>} : (vector<512x1024xf32>, vector<512x1024xf32>) -> vector<512x1024xf32>
      %89 = "stable_mosaic.math.exp"(%88) {fastmath = #arith.fastmath<none>} : (vector<512x1024xf32>) -> vector<512x1024xf32>
      %90 = "stable_mosaic.arith.subf"(%54, %85) {fastmath = #arith.fastmath<none>} : (vector<512xf32>, vector<512xf32>) -> vector<512xf32>
      %91 = "stable_mosaic.math.exp"(%90) {fastmath = #arith.fastmath<none>} : (vector<512xf32>) -> vector<512xf32>
      %92 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<512xf32>} : () -> vector<512xf32>
      %93 = "stable_mosaic.vector.multi_reduction"(%89, %92) {fastmath = #arith.fastmath<none>, kind = #vector.kind<add>, reduction_dims = array<i64: 1>} : (vector<512x1024xf32>, vector<512xf32>) -> vector<512xf32>
      %94 = "stable_mosaic.arith.mulf"(%91, %59) {fastmath = #arith.fastmath<none>} : (vector<512xf32>, vector<512xf32>) -> vector<512xf32>
      %95 = "stable_mosaic.arith.addf"(%93, %94) {fastmath = #arith.fastmath<none>} : (vector<512xf32>, vector<512xf32>) -> vector<512xf32>
      %96 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %97 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %98 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %99 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %100 = "stable_mosaic.vector.load"(%arg10, %96, %97, %98, %99) : (memref<1x1x2048x128xbf16, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x1024x128xbf16>
      %101 = "stable_mosaic.vector.shape_cast"(%100) : (vector<1x1x1024x128xbf16>) -> vector<1024x128xbf16>
      %102 = "stable_mosaic.arith.truncf"(%89) : (vector<512x1024xf32>) -> vector<512x1024xbf16>
      %103 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<512x128xf32>} : () -> vector<512x128xf32>
      %104 = "stable_mosaic.tpu.matmul"(%102, %101, %103) {dimension_numbers = #tpu.dot_dimension_numbers<[1], [0], [0], [1], [0, 0, 1, 1], [], []>, transpose_lhs = false, transpose_lhs_hint = false, transpose_rhs = false} : (vector<512x1024xbf16>, vector<1024x128xbf16>, vector<512x128xf32>) -> vector<512x128xf32>
      %105 = "stable_mosaic.vector.shape_cast"(%91) : (vector<512xf32>) -> vector<512x1xf32>
      %106 = "stable_mosaic.vector.broadcast"(%105) : (vector<512x1xf32>) -> vector<512x128xf32>
      %107 = "stable_mosaic.arith.mulf"(%65, %106) {fastmath = #arith.fastmath<none>} : (vector<512x128xf32>, vector<512x128xf32>) -> vector<512x128xf32>
      %108 = "stable_mosaic.arith.addf"(%107, %104) {fastmath = #arith.fastmath<none>} : (vector<512x128xf32>, vector<512x128xf32>) -> vector<512x128xf32>
      %109 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %110 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %111 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %112 = "stable_mosaic.vector.load"(%arg12, %109, %110, %111) : (memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> vector<1x1x512xf32>
      %113 = "stable_mosaic.vector.shape_cast"(%112) : (vector<1x1x512xf32>) -> vector<512xf32>
      %114 = "stable_mosaic.vector.shape_cast"(%85) : (vector<512xf32>) -> vector<1x1x512xf32>
      "stable_mosaic.tpu.vector_store"(%114, %arg12, %109, %110, %111) {add = false, operandSegmentSizes = array<i32: 1, 1, 3, 0>, strides = array<i32>} : (vector<1x1x512xf32>, memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> ()
      %115 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %116 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %117 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %118 = "stable_mosaic.vector.load"(%arg13, %115, %116, %117) : (memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> vector<1x1x512xf32>
      %119 = "stable_mosaic.vector.shape_cast"(%118) : (vector<1x1x512xf32>) -> vector<512xf32>
      %120 = "stable_mosaic.vector.shape_cast"(%95) : (vector<512xf32>) -> vector<1x1x512xf32>
      "stable_mosaic.tpu.vector_store"(%120, %arg13, %115, %116, %117) {add = false, operandSegmentSizes = array<i32: 1, 1, 3, 0>, strides = array<i32>} : (vector<1x1x512xf32>, memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> ()
      %121 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %122 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %123 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %124 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %125 = "stable_mosaic.vector.load"(%arg14, %121, %122, %123, %124) : (memref<1x1x512x128xf32, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x512x128xf32>
      %126 = "stable_mosaic.vector.shape_cast"(%125) : (vector<1x1x512x128xf32>) -> vector<512x128xf32>
      %127 = "stable_mosaic.vector.shape_cast"(%108) : (vector<512x128xf32>) -> vector<1x1x512x128xf32>
      "stable_mosaic.tpu.vector_store"(%127, %arg14, %121, %122, %123, %124) {add = false, operandSegmentSizes = array<i32: 1, 1, 4, 0>, strides = array<i32>} : (vector<1x1x512x128xf32>, memref<1x1x512x128xf32, #tpu.memory_space<vmem>>, index, index, index, index) -> ()
      "stable_mosaic.scf.yield"() : () -> ()
    }, {
      "stable_mosaic.scf.yield"() : () -> ()
    }) : (i1) -> ()
    %28 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %29 = "stable_mosaic.arith.cmpi"(%22, %28) {predicate = 0 : i64} : (i32, i32) -> i1
    %30 = "stable_mosaic.arith.extui"(%29) : (i1) -> i32
    %31 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %32 = "stable_mosaic.arith.cmpi"(%30, %31) {predicate = 1 : i64} : (i32, i32) -> i1
    "stable_mosaic.scf.if"(%32) ({
      %50 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %51 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %52 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %53 = "stable_mosaic.vector.load"(%arg12, %50, %51, %52) : (memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> vector<1x1x512xf32>
      %54 = "stable_mosaic.vector.shape_cast"(%53) : (vector<1x1x512xf32>) -> vector<512xf32>
      %55 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %56 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %57 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %58 = "stable_mosaic.vector.load"(%arg13, %55, %56, %57) : (memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> vector<1x1x512xf32>
      %59 = "stable_mosaic.vector.shape_cast"(%58) : (vector<1x1x512xf32>) -> vector<512xf32>
      %60 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %61 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %62 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %63 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %64 = "stable_mosaic.vector.load"(%arg14, %60, %61, %62, %63) : (memref<1x1x512x128xf32, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x512x128xf32>
      %65 = "stable_mosaic.vector.shape_cast"(%64) : (vector<1x1x512x128xf32>) -> vector<512x128xf32>
      %66 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %67 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %68 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %69 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %70 = "stable_mosaic.vector.load"(%arg8, %66, %67, %68, %69) : (memref<1x1x512x128xbf16, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x512x128xbf16>
      %71 = "stable_mosaic.vector.shape_cast"(%70) : (vector<1x1x512x128xbf16>) -> vector<512x128xbf16>
      %72 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %73 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %74 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %75 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %76 = "stable_mosaic.vector.load"(%arg9, %72, %73, %74, %75) : (memref<1x1x2048x128xbf16, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x1024x128xbf16>
      %77 = "stable_mosaic.vector.shape_cast"(%76) : (vector<1x1x1024x128xbf16>) -> vector<1024x128xbf16>
      %78 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<512x1024xf32>} : () -> vector<512x1024xf32>
      %79 = "stable_mosaic.tpu.matmul"(%71, %77, %78) {dimension_numbers = #tpu.dot_dimension_numbers<[1], [1], [0], [0], [0, 0, 1, 0], [], []>, transpose_lhs = false, transpose_lhs_hint = false, transpose_rhs = false} : (vector<512x128xbf16>, vector<1024x128xbf16>, vector<512x1024xf32>) -> vector<512x1024xf32>
      %80 = "stable_mosaic.arith.constant"() {value = 0.0883883461 : f32} : () -> f32
      %81 = "stable_mosaic.vector.broadcast"(%80) : (f32) -> vector<512x1024xf32>
      %82 = "stable_mosaic.arith.mulf"(%79, %81) {fastmath = #arith.fastmath<none>} : (vector<512x1024xf32>, vector<512x1024xf32>) -> vector<512x1024xf32>
      %83 = "stable_mosaic.tpu.iota"() {dimensions = array<i32: 0>} : () -> vector<512x1024xi32>
      %84 = "stable_mosaic.arith.constant"() {value = 512 : i32} : () -> i32
      %85 = "stable_mosaic.arith.muli"(%2, %84) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
      %86 = "stable_mosaic.vector.broadcast"(%85) : (i32) -> vector<512x1024xi32>
      %87 = "stable_mosaic.arith.addi"(%83, %86) {overflowFlags = #arith.overflow<none>} : (vector<512x1024xi32>, vector<512x1024xi32>) -> vector<512x1024xi32>
      %88 = "stable_mosaic.tpu.iota"() {dimensions = array<i32: 1>} : () -> vector<512x1024xi32>
      %89 = "stable_mosaic.arith.constant"() {value = 2048 : i32} : () -> i32
      %90 = "stable_mosaic.arith.muli"(%5, %89) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
      %91 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
      %92 = "stable_mosaic.arith.addi"(%90, %91) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
      %93 = "stable_mosaic.vector.broadcast"(%92) : (i32) -> vector<512x1024xi32>
      %94 = "stable_mosaic.arith.addi"(%88, %93) {overflowFlags = #arith.overflow<none>} : (vector<512x1024xi32>, vector<512x1024xi32>) -> vector<512x1024xi32>
      %95 = "stable_mosaic.arith.cmpi"(%94, %87) {predicate = 3 : i64} : (vector<512x1024xi32>, vector<512x1024xi32>) -> vector<512x1024xi1>
      %96 = "stable_mosaic.arith.constant"() {value = 0.000000e+00 : f32} : () -> f32
      %97 = "stable_mosaic.arith.constant"() {value = -2.38197633E+38 : f32} : () -> f32
      %98 = "stable_mosaic.vector.broadcast"(%96) : (f32) -> vector<512x1024xf32>
      %99 = "stable_mosaic.vector.broadcast"(%97) : (f32) -> vector<512x1024xf32>
      %100 = "stable_mosaic.arith.select"(%95, %98, %99) : (vector<512x1024xi1>, vector<512x1024xf32>, vector<512x1024xf32>) -> vector<512x1024xf32>
      %101 = "stable_mosaic.arith.addf"(%82, %100) {fastmath = #arith.fastmath<none>} : (vector<512x1024xf32>, vector<512x1024xf32>) -> vector<512x1024xf32>
      %102 = "stable_mosaic.arith.constant"() {value = dense<0xFF800000> : vector<512xf32>} : () -> vector<512xf32>
      %103 = "stable_mosaic.vector.multi_reduction"(%101, %102) {fastmath = #arith.fastmath<none>, kind = #vector.kind<maximumf>, reduction_dims = array<i64: 1>} : (vector<512x1024xf32>, vector<512xf32>) -> vector<512xf32>
      %104 = "stable_mosaic.arith.maximumf"(%54, %103) {fastmath = #arith.fastmath<none>} : (vector<512xf32>, vector<512xf32>) -> vector<512xf32>
      %105 = "stable_mosaic.vector.shape_cast"(%104) : (vector<512xf32>) -> vector<512x1xf32>
      %106 = "stable_mosaic.vector.broadcast"(%105) : (vector<512x1xf32>) -> vector<512x1024xf32>
      %107 = "stable_mosaic.arith.subf"(%101, %106) {fastmath = #arith.fastmath<none>} : (vector<512x1024xf32>, vector<512x1024xf32>) -> vector<512x1024xf32>
      %108 = "stable_mosaic.math.exp"(%107) {fastmath = #arith.fastmath<none>} : (vector<512x1024xf32>) -> vector<512x1024xf32>
      %109 = "stable_mosaic.arith.constant"() {value = 0.000000e+00 : f32} : () -> f32
      %110 = "stable_mosaic.vector.broadcast"(%109) : (f32) -> vector<512x1024xf32>
      %111 = "stable_mosaic.arith.select"(%95, %108, %110) : (vector<512x1024xi1>, vector<512x1024xf32>, vector<512x1024xf32>) -> vector<512x1024xf32>
      %112 = "stable_mosaic.arith.subf"(%54, %104) {fastmath = #arith.fastmath<none>} : (vector<512xf32>, vector<512xf32>) -> vector<512xf32>
      %113 = "stable_mosaic.math.exp"(%112) {fastmath = #arith.fastmath<none>} : (vector<512xf32>) -> vector<512xf32>
      %114 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<512xf32>} : () -> vector<512xf32>
      %115 = "stable_mosaic.vector.multi_reduction"(%111, %114) {fastmath = #arith.fastmath<none>, kind = #vector.kind<add>, reduction_dims = array<i64: 1>} : (vector<512x1024xf32>, vector<512xf32>) -> vector<512xf32>
      %116 = "stable_mosaic.arith.mulf"(%113, %59) {fastmath = #arith.fastmath<none>} : (vector<512xf32>, vector<512xf32>) -> vector<512xf32>
      %117 = "stable_mosaic.arith.addf"(%115, %116) {fastmath = #arith.fastmath<none>} : (vector<512xf32>, vector<512xf32>) -> vector<512xf32>
      %118 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %119 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %120 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %121 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %122 = "stable_mosaic.vector.load"(%arg10, %118, %119, %120, %121) : (memref<1x1x2048x128xbf16, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x1024x128xbf16>
      %123 = "stable_mosaic.vector.shape_cast"(%122) : (vector<1x1x1024x128xbf16>) -> vector<1024x128xbf16>
      %124 = "stable_mosaic.arith.truncf"(%111) : (vector<512x1024xf32>) -> vector<512x1024xbf16>
      %125 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<512x128xf32>} : () -> vector<512x128xf32>
      %126 = "stable_mosaic.tpu.matmul"(%124, %123, %125) {dimension_numbers = #tpu.dot_dimension_numbers<[1], [0], [0], [1], [0, 0, 1, 1], [], []>, transpose_lhs = false, transpose_lhs_hint = false, transpose_rhs = false} : (vector<512x1024xbf16>, vector<1024x128xbf16>, vector<512x128xf32>) -> vector<512x128xf32>
      %127 = "stable_mosaic.vector.shape_cast"(%113) : (vector<512xf32>) -> vector<512x1xf32>
      %128 = "stable_mosaic.vector.broadcast"(%127) : (vector<512x1xf32>) -> vector<512x128xf32>
      %129 = "stable_mosaic.arith.mulf"(%65, %128) {fastmath = #arith.fastmath<none>} : (vector<512x128xf32>, vector<512x128xf32>) -> vector<512x128xf32>
      %130 = "stable_mosaic.arith.addf"(%129, %126) {fastmath = #arith.fastmath<none>} : (vector<512x128xf32>, vector<512x128xf32>) -> vector<512x128xf32>
      %131 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %132 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %133 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %134 = "stable_mosaic.vector.load"(%arg12, %131, %132, %133) : (memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> vector<1x1x512xf32>
      %135 = "stable_mosaic.vector.shape_cast"(%134) : (vector<1x1x512xf32>) -> vector<512xf32>
      %136 = "stable_mosaic.vector.shape_cast"(%104) : (vector<512xf32>) -> vector<1x1x512xf32>
      "stable_mosaic.tpu.vector_store"(%136, %arg12, %131, %132, %133) {add = false, operandSegmentSizes = array<i32: 1, 1, 3, 0>, strides = array<i32>} : (vector<1x1x512xf32>, memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> ()
      %137 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %138 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %139 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %140 = "stable_mosaic.vector.load"(%arg13, %137, %138, %139) : (memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> vector<1x1x512xf32>
      %141 = "stable_mosaic.vector.shape_cast"(%140) : (vector<1x1x512xf32>) -> vector<512xf32>
      %142 = "stable_mosaic.vector.shape_cast"(%117) : (vector<512xf32>) -> vector<1x1x512xf32>
      "stable_mosaic.tpu.vector_store"(%142, %arg13, %137, %138, %139) {add = false, operandSegmentSizes = array<i32: 1, 1, 3, 0>, strides = array<i32>} : (vector<1x1x512xf32>, memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> ()
      %143 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %144 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %145 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %146 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %147 = "stable_mosaic.vector.load"(%arg14, %143, %144, %145, %146) : (memref<1x1x512x128xf32, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x512x128xf32>
      %148 = "stable_mosaic.vector.shape_cast"(%147) : (vector<1x1x512x128xf32>) -> vector<512x128xf32>
      %149 = "stable_mosaic.vector.shape_cast"(%130) : (vector<512x128xf32>) -> vector<1x1x512x128xf32>
      "stable_mosaic.tpu.vector_store"(%149, %arg14, %143, %144, %145, %146) {add = false, operandSegmentSizes = array<i32: 1, 1, 4, 0>, strides = array<i32>} : (vector<1x1x512x128xf32>, memref<1x1x512x128xf32, #tpu.memory_space<vmem>>, index, index, index, index) -> ()
      "stable_mosaic.scf.yield"() : () -> ()
    }, {
      "stable_mosaic.scf.yield"() : () -> ()
    }) : (i1) -> ()
    %33 = "stable_mosaic.arith.index_cast"(%arg1) : (i32) -> index
    %34 = "stable_mosaic.arith.constant"() {value = 1 : index} : () -> index
    %35 = "stable_mosaic.memref.load"(%arg5, %33, %34) : (memref<64x2xi8, #tpu.memory_space<smem>>, index, index) -> i8
    %36 = "stable_mosaic.arith.extsi"(%35) : (i8) -> i32
    %37 = "stable_mosaic.arith.constant"() {value = 2 : i32} : () -> i32
    %38 = "stable_mosaic.arith.cmpi"(%36, %37) {predicate = 0 : i64} : (i32, i32) -> i1
    %39 = "stable_mosaic.arith.extui"(%38) : (i1) -> i32
    %40 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %41 = "stable_mosaic.arith.cmpi"(%39, %40) {predicate = 1 : i64} : (i32, i32) -> i1
    "stable_mosaic.scf.if"(%41) ({
      %50 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %51 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %52 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %53 = "stable_mosaic.vector.load"(%arg12, %50, %51, %52) : (memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> vector<1x1x512xf32>
      %54 = "stable_mosaic.vector.shape_cast"(%53) : (vector<1x1x512xf32>) -> vector<512xf32>
      %55 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %56 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %57 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %58 = "stable_mosaic.vector.load"(%arg13, %55, %56, %57) : (memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> vector<1x1x512xf32>
      %59 = "stable_mosaic.vector.shape_cast"(%58) : (vector<1x1x512xf32>) -> vector<512xf32>
      %60 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %61 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %62 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %63 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %64 = "stable_mosaic.vector.load"(%arg14, %60, %61, %62, %63) : (memref<1x1x512x128xf32, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x512x128xf32>
      %65 = "stable_mosaic.vector.shape_cast"(%64) : (vector<1x1x512x128xf32>) -> vector<512x128xf32>
      %66 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %67 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %68 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %69 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %70 = "stable_mosaic.vector.load"(%arg8, %66, %67, %68, %69) : (memref<1x1x512x128xbf16, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x512x128xbf16>
      %71 = "stable_mosaic.vector.shape_cast"(%70) : (vector<1x1x512x128xbf16>) -> vector<512x128xbf16>
      %72 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %73 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %74 = "stable_mosaic.arith.constant"() {value = 1024 : index} : () -> index
      %75 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %76 = "stable_mosaic.vector.load"(%arg9, %72, %73, %74, %75) : (memref<1x1x2048x128xbf16, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x1024x128xbf16>
      %77 = "stable_mosaic.vector.shape_cast"(%76) : (vector<1x1x1024x128xbf16>) -> vector<1024x128xbf16>
      %78 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<512x1024xf32>} : () -> vector<512x1024xf32>
      %79 = "stable_mosaic.tpu.matmul"(%71, %77, %78) {dimension_numbers = #tpu.dot_dimension_numbers<[1], [1], [0], [0], [0, 0, 1, 0], [], []>, transpose_lhs = false, transpose_lhs_hint = false, transpose_rhs = false} : (vector<512x128xbf16>, vector<1024x128xbf16>, vector<512x1024xf32>) -> vector<512x1024xf32>
      %80 = "stable_mosaic.arith.constant"() {value = 0.0883883461 : f32} : () -> f32
      %81 = "stable_mosaic.vector.broadcast"(%80) : (f32) -> vector<512x1024xf32>
      %82 = "stable_mosaic.arith.mulf"(%79, %81) {fastmath = #arith.fastmath<none>} : (vector<512x1024xf32>, vector<512x1024xf32>) -> vector<512x1024xf32>
      %83 = "stable_mosaic.arith.constant"() {value = dense<0xFF800000> : vector<512xf32>} : () -> vector<512xf32>
      %84 = "stable_mosaic.vector.multi_reduction"(%82, %83) {fastmath = #arith.fastmath<none>, kind = #vector.kind<maximumf>, reduction_dims = array<i64: 1>} : (vector<512x1024xf32>, vector<512xf32>) -> vector<512xf32>
      %85 = "stable_mosaic.arith.maximumf"(%54, %84) {fastmath = #arith.fastmath<none>} : (vector<512xf32>, vector<512xf32>) -> vector<512xf32>
      %86 = "stable_mosaic.vector.shape_cast"(%85) : (vector<512xf32>) -> vector<512x1xf32>
      %87 = "stable_mosaic.vector.broadcast"(%86) : (vector<512x1xf32>) -> vector<512x1024xf32>
      %88 = "stable_mosaic.arith.subf"(%82, %87) {fastmath = #arith.fastmath<none>} : (vector<512x1024xf32>, vector<512x1024xf32>) -> vector<512x1024xf32>
      %89 = "stable_mosaic.math.exp"(%88) {fastmath = #arith.fastmath<none>} : (vector<512x1024xf32>) -> vector<512x1024xf32>
      %90 = "stable_mosaic.arith.subf"(%54, %85) {fastmath = #arith.fastmath<none>} : (vector<512xf32>, vector<512xf32>) -> vector<512xf32>
      %91 = "stable_mosaic.math.exp"(%90) {fastmath = #arith.fastmath<none>} : (vector<512xf32>) -> vector<512xf32>
      %92 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<512xf32>} : () -> vector<512xf32>
      %93 = "stable_mosaic.vector.multi_reduction"(%89, %92) {fastmath = #arith.fastmath<none>, kind = #vector.kind<add>, reduction_dims = array<i64: 1>} : (vector<512x1024xf32>, vector<512xf32>) -> vector<512xf32>
      %94 = "stable_mosaic.arith.mulf"(%91, %59) {fastmath = #arith.fastmath<none>} : (vector<512xf32>, vector<512xf32>) -> vector<512xf32>
      %95 = "stable_mosaic.arith.addf"(%93, %94) {fastmath = #arith.fastmath<none>} : (vector<512xf32>, vector<512xf32>) -> vector<512xf32>
      %96 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %97 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %98 = "stable_mosaic.arith.constant"() {value = 1024 : index} : () -> index
      %99 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %100 = "stable_mosaic.vector.load"(%arg10, %96, %97, %98, %99) : (memref<1x1x2048x128xbf16, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x1024x128xbf16>
      %101 = "stable_mosaic.vector.shape_cast"(%100) : (vector<1x1x1024x128xbf16>) -> vector<1024x128xbf16>
      %102 = "stable_mosaic.arith.truncf"(%89) : (vector<512x1024xf32>) -> vector<512x1024xbf16>
      %103 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<512x128xf32>} : () -> vector<512x128xf32>
      %104 = "stable_mosaic.tpu.matmul"(%102, %101, %103) {dimension_numbers = #tpu.dot_dimension_numbers<[1], [0], [0], [1], [0, 0, 1, 1], [], []>, transpose_lhs = false, transpose_lhs_hint = false, transpose_rhs = false} : (vector<512x1024xbf16>, vector<1024x128xbf16>, vector<512x128xf32>) -> vector<512x128xf32>
      %105 = "stable_mosaic.vector.shape_cast"(%91) : (vector<512xf32>) -> vector<512x1xf32>
      %106 = "stable_mosaic.vector.broadcast"(%105) : (vector<512x1xf32>) -> vector<512x128xf32>
      %107 = "stable_mosaic.arith.mulf"(%65, %106) {fastmath = #arith.fastmath<none>} : (vector<512x128xf32>, vector<512x128xf32>) -> vector<512x128xf32>
      %108 = "stable_mosaic.arith.addf"(%107, %104) {fastmath = #arith.fastmath<none>} : (vector<512x128xf32>, vector<512x128xf32>) -> vector<512x128xf32>
      %109 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %110 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %111 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %112 = "stable_mosaic.vector.load"(%arg12, %109, %110, %111) : (memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> vector<1x1x512xf32>
      %113 = "stable_mosaic.vector.shape_cast"(%112) : (vector<1x1x512xf32>) -> vector<512xf32>
      %114 = "stable_mosaic.vector.shape_cast"(%85) : (vector<512xf32>) -> vector<1x1x512xf32>
      "stable_mosaic.tpu.vector_store"(%114, %arg12, %109, %110, %111) {add = false, operandSegmentSizes = array<i32: 1, 1, 3, 0>, strides = array<i32>} : (vector<1x1x512xf32>, memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> ()
      %115 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %116 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %117 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %118 = "stable_mosaic.vector.load"(%arg13, %115, %116, %117) : (memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> vector<1x1x512xf32>
      %119 = "stable_mosaic.vector.shape_cast"(%118) : (vector<1x1x512xf32>) -> vector<512xf32>
      %120 = "stable_mosaic.vector.shape_cast"(%95) : (vector<512xf32>) -> vector<1x1x512xf32>
      "stable_mosaic.tpu.vector_store"(%120, %arg13, %115, %116, %117) {add = false, operandSegmentSizes = array<i32: 1, 1, 3, 0>, strides = array<i32>} : (vector<1x1x512xf32>, memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> ()
      %121 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %122 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %123 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %124 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %125 = "stable_mosaic.vector.load"(%arg14, %121, %122, %123, %124) : (memref<1x1x512x128xf32, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x512x128xf32>
      %126 = "stable_mosaic.vector.shape_cast"(%125) : (vector<1x1x512x128xf32>) -> vector<512x128xf32>
      %127 = "stable_mosaic.vector.shape_cast"(%108) : (vector<512x128xf32>) -> vector<1x1x512x128xf32>
      "stable_mosaic.tpu.vector_store"(%127, %arg14, %121, %122, %123, %124) {add = false, operandSegmentSizes = array<i32: 1, 1, 4, 0>, strides = array<i32>} : (vector<1x1x512x128xf32>, memref<1x1x512x128xf32, #tpu.memory_space<vmem>>, index, index, index, index) -> ()
      "stable_mosaic.scf.yield"() : () -> ()
    }, {
      "stable_mosaic.scf.yield"() : () -> ()
    }) : (i1) -> ()
    %42 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %43 = "stable_mosaic.arith.cmpi"(%36, %42) {predicate = 0 : i64} : (i32, i32) -> i1
    %44 = "stable_mosaic.arith.extui"(%43) : (i1) -> i32
    %45 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %46 = "stable_mosaic.arith.cmpi"(%44, %45) {predicate = 1 : i64} : (i32, i32) -> i1
    "stable_mosaic.scf.if"(%46) ({
      %50 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %51 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %52 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %53 = "stable_mosaic.vector.load"(%arg12, %50, %51, %52) : (memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> vector<1x1x512xf32>
      %54 = "stable_mosaic.vector.shape_cast"(%53) : (vector<1x1x512xf32>) -> vector<512xf32>
      %55 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %56 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %57 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %58 = "stable_mosaic.vector.load"(%arg13, %55, %56, %57) : (memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> vector<1x1x512xf32>
      %59 = "stable_mosaic.vector.shape_cast"(%58) : (vector<1x1x512xf32>) -> vector<512xf32>
      %60 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %61 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %62 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %63 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %64 = "stable_mosaic.vector.load"(%arg14, %60, %61, %62, %63) : (memref<1x1x512x128xf32, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x512x128xf32>
      %65 = "stable_mosaic.vector.shape_cast"(%64) : (vector<1x1x512x128xf32>) -> vector<512x128xf32>
      %66 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %67 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %68 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %69 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %70 = "stable_mosaic.vector.load"(%arg8, %66, %67, %68, %69) : (memref<1x1x512x128xbf16, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x512x128xbf16>
      %71 = "stable_mosaic.vector.shape_cast"(%70) : (vector<1x1x512x128xbf16>) -> vector<512x128xbf16>
      %72 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %73 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %74 = "stable_mosaic.arith.constant"() {value = 1024 : index} : () -> index
      %75 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %76 = "stable_mosaic.vector.load"(%arg9, %72, %73, %74, %75) : (memref<1x1x2048x128xbf16, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x1024x128xbf16>
      %77 = "stable_mosaic.vector.shape_cast"(%76) : (vector<1x1x1024x128xbf16>) -> vector<1024x128xbf16>
      %78 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<512x1024xf32>} : () -> vector<512x1024xf32>
      %79 = "stable_mosaic.tpu.matmul"(%71, %77, %78) {dimension_numbers = #tpu.dot_dimension_numbers<[1], [1], [0], [0], [0, 0, 1, 0], [], []>, transpose_lhs = false, transpose_lhs_hint = false, transpose_rhs = false} : (vector<512x128xbf16>, vector<1024x128xbf16>, vector<512x1024xf32>) -> vector<512x1024xf32>
      %80 = "stable_mosaic.arith.constant"() {value = 0.0883883461 : f32} : () -> f32
      %81 = "stable_mosaic.vector.broadcast"(%80) : (f32) -> vector<512x1024xf32>
      %82 = "stable_mosaic.arith.mulf"(%79, %81) {fastmath = #arith.fastmath<none>} : (vector<512x1024xf32>, vector<512x1024xf32>) -> vector<512x1024xf32>
      %83 = "stable_mosaic.tpu.iota"() {dimensions = array<i32: 0>} : () -> vector<512x1024xi32>
      %84 = "stable_mosaic.arith.constant"() {value = 512 : i32} : () -> i32
      %85 = "stable_mosaic.arith.muli"(%2, %84) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
      %86 = "stable_mosaic.vector.broadcast"(%85) : (i32) -> vector<512x1024xi32>
      %87 = "stable_mosaic.arith.addi"(%83, %86) {overflowFlags = #arith.overflow<none>} : (vector<512x1024xi32>, vector<512x1024xi32>) -> vector<512x1024xi32>
      %88 = "stable_mosaic.tpu.iota"() {dimensions = array<i32: 1>} : () -> vector<512x1024xi32>
      %89 = "stable_mosaic.arith.constant"() {value = 2048 : i32} : () -> i32
      %90 = "stable_mosaic.arith.muli"(%5, %89) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
      %91 = "stable_mosaic.arith.constant"() {value = 1024 : i32} : () -> i32
      %92 = "stable_mosaic.arith.addi"(%90, %91) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
      %93 = "stable_mosaic.vector.broadcast"(%92) : (i32) -> vector<512x1024xi32>
      %94 = "stable_mosaic.arith.addi"(%88, %93) {overflowFlags = #arith.overflow<none>} : (vector<512x1024xi32>, vector<512x1024xi32>) -> vector<512x1024xi32>
      %95 = "stable_mosaic.arith.cmpi"(%94, %87) {predicate = 3 : i64} : (vector<512x1024xi32>, vector<512x1024xi32>) -> vector<512x1024xi1>
      %96 = "stable_mosaic.arith.constant"() {value = 0.000000e+00 : f32} : () -> f32
      %97 = "stable_mosaic.arith.constant"() {value = -2.38197633E+38 : f32} : () -> f32
      %98 = "stable_mosaic.vector.broadcast"(%96) : (f32) -> vector<512x1024xf32>
      %99 = "stable_mosaic.vector.broadcast"(%97) : (f32) -> vector<512x1024xf32>
      %100 = "stable_mosaic.arith.select"(%95, %98, %99) : (vector<512x1024xi1>, vector<512x1024xf32>, vector<512x1024xf32>) -> vector<512x1024xf32>
      %101 = "stable_mosaic.arith.addf"(%82, %100) {fastmath = #arith.fastmath<none>} : (vector<512x1024xf32>, vector<512x1024xf32>) -> vector<512x1024xf32>
      %102 = "stable_mosaic.arith.constant"() {value = dense<0xFF800000> : vector<512xf32>} : () -> vector<512xf32>
      %103 = "stable_mosaic.vector.multi_reduction"(%101, %102) {fastmath = #arith.fastmath<none>, kind = #vector.kind<maximumf>, reduction_dims = array<i64: 1>} : (vector<512x1024xf32>, vector<512xf32>) -> vector<512xf32>
      %104 = "stable_mosaic.arith.maximumf"(%54, %103) {fastmath = #arith.fastmath<none>} : (vector<512xf32>, vector<512xf32>) -> vector<512xf32>
      %105 = "stable_mosaic.vector.shape_cast"(%104) : (vector<512xf32>) -> vector<512x1xf32>
      %106 = "stable_mosaic.vector.broadcast"(%105) : (vector<512x1xf32>) -> vector<512x1024xf32>
      %107 = "stable_mosaic.arith.subf"(%101, %106) {fastmath = #arith.fastmath<none>} : (vector<512x1024xf32>, vector<512x1024xf32>) -> vector<512x1024xf32>
      %108 = "stable_mosaic.math.exp"(%107) {fastmath = #arith.fastmath<none>} : (vector<512x1024xf32>) -> vector<512x1024xf32>
      %109 = "stable_mosaic.arith.constant"() {value = 0.000000e+00 : f32} : () -> f32
      %110 = "stable_mosaic.vector.broadcast"(%109) : (f32) -> vector<512x1024xf32>
      %111 = "stable_mosaic.arith.select"(%95, %108, %110) : (vector<512x1024xi1>, vector<512x1024xf32>, vector<512x1024xf32>) -> vector<512x1024xf32>
      %112 = "stable_mosaic.arith.subf"(%54, %104) {fastmath = #arith.fastmath<none>} : (vector<512xf32>, vector<512xf32>) -> vector<512xf32>
      %113 = "stable_mosaic.math.exp"(%112) {fastmath = #arith.fastmath<none>} : (vector<512xf32>) -> vector<512xf32>
      %114 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<512xf32>} : () -> vector<512xf32>
      %115 = "stable_mosaic.vector.multi_reduction"(%111, %114) {fastmath = #arith.fastmath<none>, kind = #vector.kind<add>, reduction_dims = array<i64: 1>} : (vector<512x1024xf32>, vector<512xf32>) -> vector<512xf32>
      %116 = "stable_mosaic.arith.mulf"(%113, %59) {fastmath = #arith.fastmath<none>} : (vector<512xf32>, vector<512xf32>) -> vector<512xf32>
      %117 = "stable_mosaic.arith.addf"(%115, %116) {fastmath = #arith.fastmath<none>} : (vector<512xf32>, vector<512xf32>) -> vector<512xf32>
      %118 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %119 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %120 = "stable_mosaic.arith.constant"() {value = 1024 : index} : () -> index
      %121 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %122 = "stable_mosaic.vector.load"(%arg10, %118, %119, %120, %121) : (memref<1x1x2048x128xbf16, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x1024x128xbf16>
      %123 = "stable_mosaic.vector.shape_cast"(%122) : (vector<1x1x1024x128xbf16>) -> vector<1024x128xbf16>
      %124 = "stable_mosaic.arith.truncf"(%111) : (vector<512x1024xf32>) -> vector<512x1024xbf16>
      %125 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<512x128xf32>} : () -> vector<512x128xf32>
      %126 = "stable_mosaic.tpu.matmul"(%124, %123, %125) {dimension_numbers = #tpu.dot_dimension_numbers<[1], [0], [0], [1], [0, 0, 1, 1], [], []>, transpose_lhs = false, transpose_lhs_hint = false, transpose_rhs = false} : (vector<512x1024xbf16>, vector<1024x128xbf16>, vector<512x128xf32>) -> vector<512x128xf32>
      %127 = "stable_mosaic.vector.shape_cast"(%113) : (vector<512xf32>) -> vector<512x1xf32>
      %128 = "stable_mosaic.vector.broadcast"(%127) : (vector<512x1xf32>) -> vector<512x128xf32>
      %129 = "stable_mosaic.arith.mulf"(%65, %128) {fastmath = #arith.fastmath<none>} : (vector<512x128xf32>, vector<512x128xf32>) -> vector<512x128xf32>
      %130 = "stable_mosaic.arith.addf"(%129, %126) {fastmath = #arith.fastmath<none>} : (vector<512x128xf32>, vector<512x128xf32>) -> vector<512x128xf32>
      %131 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %132 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %133 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %134 = "stable_mosaic.vector.load"(%arg12, %131, %132, %133) : (memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> vector<1x1x512xf32>
      %135 = "stable_mosaic.vector.shape_cast"(%134) : (vector<1x1x512xf32>) -> vector<512xf32>
      %136 = "stable_mosaic.vector.shape_cast"(%104) : (vector<512xf32>) -> vector<1x1x512xf32>
      "stable_mosaic.tpu.vector_store"(%136, %arg12, %131, %132, %133) {add = false, operandSegmentSizes = array<i32: 1, 1, 3, 0>, strides = array<i32>} : (vector<1x1x512xf32>, memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> ()
      %137 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %138 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %139 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %140 = "stable_mosaic.vector.load"(%arg13, %137, %138, %139) : (memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> vector<1x1x512xf32>
      %141 = "stable_mosaic.vector.shape_cast"(%140) : (vector<1x1x512xf32>) -> vector<512xf32>
      %142 = "stable_mosaic.vector.shape_cast"(%117) : (vector<512xf32>) -> vector<1x1x512xf32>
      "stable_mosaic.tpu.vector_store"(%142, %arg13, %137, %138, %139) {add = false, operandSegmentSizes = array<i32: 1, 1, 3, 0>, strides = array<i32>} : (vector<1x1x512xf32>, memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> ()
      %143 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %144 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %145 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %146 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %147 = "stable_mosaic.vector.load"(%arg14, %143, %144, %145, %146) : (memref<1x1x512x128xf32, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x512x128xf32>
      %148 = "stable_mosaic.vector.shape_cast"(%147) : (vector<1x1x512x128xf32>) -> vector<512x128xf32>
      %149 = "stable_mosaic.vector.shape_cast"(%130) : (vector<512x128xf32>) -> vector<1x1x512x128xf32>
      "stable_mosaic.tpu.vector_store"(%149, %arg14, %143, %144, %145, %146) {add = false, operandSegmentSizes = array<i32: 1, 1, 4, 0>, strides = array<i32>} : (vector<1x1x512x128xf32>, memref<1x1x512x128xf32, #tpu.memory_space<vmem>>, index, index, index, index) -> ()
      "stable_mosaic.scf.yield"() : () -> ()
    }, {
      "stable_mosaic.scf.yield"() : () -> ()
    }) : (i1) -> ()
    %47 = "stable_mosaic.arith.extui"(%15) : (i1) -> i32
    %48 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %49 = "stable_mosaic.arith.cmpi"(%47, %48) {predicate = 1 : i64} : (i32, i32) -> i1
    "stable_mosaic.scf.if"(%49) ({
      %50 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %51 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %52 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %53 = "stable_mosaic.vector.load"(%arg13, %50, %51, %52) : (memref<1x1x512xf32, #tpu.memory_space<vmem>>, index, index, index) -> vector<1x1x512xf32>
      %54 = "stable_mosaic.vector.shape_cast"(%53) : (vector<1x1x512xf32>) -> vector<512xf32>
      %55 = "stable_mosaic.arith.constant"() {value = 0.000000e+00 : f32} : () -> f32
      %56 = "stable_mosaic.vector.broadcast"(%55) : (f32) -> vector<512xf32>
      %57 = "stable_mosaic.arith.cmpf"(%54, %56) {fastmath = #arith.fastmath<none>, predicate = 5 : i64} : (vector<512xf32>, vector<512xf32>) -> vector<512xi1>
      %58 = "stable_mosaic.arith.constant"() {value = 1.000000e+00 : f32} : () -> f32
      %59 = "stable_mosaic.vector.broadcast"(%58) : (f32) -> vector<512xf32>
      %60 = "stable_mosaic.arith.divf"(%59, %54) {fastmath = #arith.fastmath<none>} : (vector<512xf32>, vector<512xf32>) -> vector<512xf32>
      %61 = "stable_mosaic.arith.constant"() {value = 1.000000e+00 : f32} : () -> f32
      %62 = "stable_mosaic.vector.broadcast"(%61) : (f32) -> vector<512xf32>
      %63 = "stable_mosaic.arith.select"(%57, %62, %60) : (vector<512xi1>, vector<512xf32>, vector<512xf32>) -> vector<512xf32>
      %64 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %65 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %66 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %67 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %68 = "stable_mosaic.vector.load"(%arg14, %64, %65, %66, %67) : (memref<1x1x512x128xf32, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x512x128xf32>
      %69 = "stable_mosaic.vector.shape_cast"(%68) : (vector<1x1x512x128xf32>) -> vector<512x128xf32>
      %70 = "stable_mosaic.vector.shape_cast"(%63) : (vector<512xf32>) -> vector<512x1xf32>
      %71 = "stable_mosaic.vector.broadcast"(%70) : (vector<512x1xf32>) -> vector<512x128xf32>
      %72 = "stable_mosaic.arith.mulf"(%69, %71) {fastmath = #arith.fastmath<none>} : (vector<512x128xf32>, vector<512x128xf32>) -> vector<512x128xf32>
      %73 = "stable_mosaic.arith.truncf"(%72) : (vector<512x128xf32>) -> vector<512x128xbf16>
      %74 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %75 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %76 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %77 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %78 = "stable_mosaic.vector.load"(%arg11, %74, %75, %76, %77) : (memref<1x1x512x128xbf16, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x512x128xbf16>
      %79 = "stable_mosaic.vector.shape_cast"(%78) : (vector<1x1x512x128xbf16>) -> vector<512x128xbf16>
      %80 = "stable_mosaic.vector.shape_cast"(%73) : (vector<512x128xbf16>) -> vector<1x1x512x128xbf16>
      "stable_mosaic.tpu.vector_store"(%80, %arg11, %74, %75, %76, %77) {add = false, operandSegmentSizes = array<i32: 1, 1, 4, 0>, strides = array<i32>} : (vector<1x1x512x128xbf16>, memref<1x1x512x128xbf16, #tpu.memory_space<vmem>>, index, index, index, index) -> ()
      "stable_mosaic.scf.yield"() : () -> ()
    }, {
      "stable_mosaic.scf.yield"() : () -> ()
    }) : (i1) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [#tpu.dimension_semantics<parallel>, #tpu.dimension_semantics<arbitrary>], function_type = (i32, i32, memref<64xi8, #tpu.memory_space<smem>>, memref<64xi8, #tpu.memory_space<smem>>, memref<64xi8, #tpu.memory_space<smem>>, memref<64x2xi8, #tpu.memory_space<smem>>, memref<64xi8, #tpu.memory_space<smem>>, memref<64xi8, #tpu.memory_space<smem>>, memref<1x1x512x128xbf16, #tpu.memory_space<vmem>>, memref<1x1x2048x128xbf16, #tpu.memory_space<vmem>>, memref<1x1x2048x128xbf16, #tpu.memory_space<vmem>>, memref<1x1x512x128xbf16, #tpu.memory_space<vmem>>, memref<1x1x512xf32, #tpu.memory_space<vmem>>, memref<1x1x512xf32, #tpu.memory_space<vmem>>, memref<1x1x512x128xf32, #tpu.memory_space<vmem>>) -> (), iteration_bounds = array<i64: 96, -9223372036854775808>, scalar_prefetch = 6 : i64, scratch_operands = 3 : i64, sym_name = "flex_attention_fwd", tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @transform_0, window_bounds = array<i64: 1, 1, 512, 128>}, {transform_indices = @transform_1, window_bounds = array<i64: 1, 1, 2048, 128>}, {transform_indices = @transform_2, window_bounds = array<i64: 1, 1, 2048, 128>}, {transform_indices = @transform_3, window_bounds = array<i64: 1, 1, 512, 128>}]} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: i32, %arg1: i32, %arg2: memref<64xi8, #tpu.memory_space<smem>>, %arg3: memref<64xi8, #tpu.memory_space<smem>>, %arg4: memref<64xi8, #tpu.memory_space<smem>>, %arg5: memref<64x2xi8, #tpu.memory_space<smem>>, %arg6: memref<64xi8, #tpu.memory_space<smem>>, %arg7: memref<64xi8, #tpu.memory_space<smem>>):
    %0 = "stable_mosaic.arith.index_cast"(%arg1) : (i32) -> index
    %1 = "stable_mosaic.memref.load"(%arg2, %0) : (memref<64xi8, #tpu.memory_space<smem>>, index) -> i8
    %2 = "stable_mosaic.arith.extsi"(%1) : (i8) -> i32
    %3 = "stable_mosaic.arith.index_cast"(%arg1) : (i32) -> index
    %4 = "stable_mosaic.memref.load"(%arg3, %3) : (memref<64xi8, #tpu.memory_space<smem>>, index) -> i8
    %5 = "stable_mosaic.arith.extsi"(%4) : (i8) -> i32
    %6 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %7 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%2, %arg0, %5, %6) : (i32, i32, i32, i32) -> ()
  }) {function_type = (i32, i32, memref<64xi8, #tpu.memory_space<smem>>, memref<64xi8, #tpu.memory_space<smem>>, memref<64xi8, #tpu.memory_space<smem>>, memref<64x2xi8, #tpu.memory_space<smem>>, memref<64xi8, #tpu.memory_space<smem>>, memref<64xi8, #tpu.memory_space<smem>>) -> (i32, i32, i32, i32), sym_name = "transform_0"} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: i32, %arg1: i32, %arg2: memref<64xi8, #tpu.memory_space<smem>>, %arg3: memref<64xi8, #tpu.memory_space<smem>>, %arg4: memref<64xi8, #tpu.memory_space<smem>>, %arg5: memref<64x2xi8, #tpu.memory_space<smem>>, %arg6: memref<64xi8, #tpu.memory_space<smem>>, %arg7: memref<64xi8, #tpu.memory_space<smem>>):
    %0 = "stable_mosaic.arith.index_cast"(%arg1) : (i32) -> index
    %1 = "stable_mosaic.memref.load"(%arg2, %0) : (memref<64xi8, #tpu.memory_space<smem>>, index) -> i8
    %2 = "stable_mosaic.arith.extsi"(%1) : (i8) -> i32
    %3 = "stable_mosaic.arith.index_cast"(%arg1) : (i32) -> index
    %4 = "stable_mosaic.memref.load"(%arg4, %3) : (memref<64xi8, #tpu.memory_space<smem>>, index) -> i8
    %5 = "stable_mosaic.arith.extsi"(%4) : (i8) -> i32
    %6 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %7 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%2, %arg0, %5, %6) : (i32, i32, i32, i32) -> ()
  }) {function_type = (i32, i32, memref<64xi8, #tpu.memory_space<smem>>, memref<64xi8, #tpu.memory_space<smem>>, memref<64xi8, #tpu.memory_space<smem>>, memref<64x2xi8, #tpu.memory_space<smem>>, memref<64xi8, #tpu.memory_space<smem>>, memref<64xi8, #tpu.memory_space<smem>>) -> (i32, i32, i32, i32), sym_name = "transform_1"} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: i32, %arg1: i32, %arg2: memref<64xi8, #tpu.memory_space<smem>>, %arg3: memref<64xi8, #tpu.memory_space<smem>>, %arg4: memref<64xi8, #tpu.memory_space<smem>>, %arg5: memref<64x2xi8, #tpu.memory_space<smem>>, %arg6: memref<64xi8, #tpu.memory_space<smem>>, %arg7: memref<64xi8, #tpu.memory_space<smem>>):
    %0 = "stable_mosaic.arith.index_cast"(%arg1) : (i32) -> index
    %1 = "stable_mosaic.memref.load"(%arg2, %0) : (memref<64xi8, #tpu.memory_space<smem>>, index) -> i8
    %2 = "stable_mosaic.arith.extsi"(%1) : (i8) -> i32
    %3 = "stable_mosaic.arith.index_cast"(%arg1) : (i32) -> index
    %4 = "stable_mosaic.memref.load"(%arg4, %3) : (memref<64xi8, #tpu.memory_space<smem>>, index) -> i8
    %5 = "stable_mosaic.arith.extsi"(%4) : (i8) -> i32
    %6 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %7 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%2, %arg0, %5, %6) : (i32, i32, i32, i32) -> ()
  }) {function_type = (i32, i32, memref<64xi8, #tpu.memory_space<smem>>, memref<64xi8, #tpu.memory_space<smem>>, memref<64xi8, #tpu.memory_space<smem>>, memref<64x2xi8, #tpu.memory_space<smem>>, memref<64xi8, #tpu.memory_space<smem>>, memref<64xi8, #tpu.memory_space<smem>>) -> (i32, i32, i32, i32), sym_name = "transform_2"} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: i32, %arg1: i32, %arg2: memref<64xi8, #tpu.memory_space<smem>>, %arg3: memref<64xi8, #tpu.memory_space<smem>>, %arg4: memref<64xi8, #tpu.memory_space<smem>>, %arg5: memref<64x2xi8, #tpu.memory_space<smem>>, %arg6: memref<64xi8, #tpu.memory_space<smem>>, %arg7: memref<64xi8, #tpu.memory_space<smem>>):
    %0 = "stable_mosaic.arith.index_cast"(%arg1) : (i32) -> index
    %1 = "stable_mosaic.memref.load"(%arg2, %0) : (memref<64xi8, #tpu.memory_space<smem>>, index) -> i8
    %2 = "stable_mosaic.arith.extsi"(%1) : (i8) -> i32
    %3 = "stable_mosaic.arith.index_cast"(%arg1) : (i32) -> index
    %4 = "stable_mosaic.memref.load"(%arg3, %3) : (memref<64xi8, #tpu.memory_space<smem>>, index) -> i8
    %5 = "stable_mosaic.arith.extsi"(%4) : (i8) -> i32
    %6 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %7 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%2, %arg0, %5, %6) : (i32, i32, i32, i32) -> ()
  }) {function_type = (i32, i32, memref<64xi8, #tpu.memory_space<smem>>, memref<64xi8, #tpu.memory_space<smem>>, memref<64xi8, #tpu.memory_space<smem>>, memref<64x2xi8, #tpu.memory_space<smem>>, memref<64xi8, #tpu.memory_space<smem>>, memref<64xi8, #tpu.memory_space<smem>>) -> (i32, i32, i32, i32), sym_name = "transform_3"} : () -> ()
}
