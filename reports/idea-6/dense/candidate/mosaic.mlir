module @rpa_q_subchunks_full_kv_probe attributes {stable_mosaic.version = 20 : i64} {
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: i32, %arg1: i32, %arg2: i32, %arg3: memref<1x1x512x128xbf16, #tpu.memory_space<vmem>>, %arg4: memref<1x1x8192x128xbf16, #tpu.memory_space<vmem>>, %arg5: memref<1x1x8192x128xbf16, #tpu.memory_space<vmem>>, %arg6: memref<1x1x512x128xbf16, #tpu.memory_space<vmem>>):
    %0 = "stable_mosaic.arith.constant"() {value = 512 : i32} : () -> i32
    %1 = "stable_mosaic.arith.muli"(%arg2, %0) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %2 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %3 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %4 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %5 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %6 = "stable_mosaic.vector.load"(%arg3, %2, %3, %4, %5) : (memref<1x1x512x128xbf16, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x256x128xbf16>
    %7 = "stable_mosaic.vector.shape_cast"(%6) : (vector<1x1x256x128xbf16>) -> vector<256x128xbf16>
    %8 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %9 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %10 = "stable_mosaic.arith.constant"() {value = 256 : index} : () -> index
    %11 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %12 = "stable_mosaic.vector.load"(%arg3, %8, %9, %10, %11) : (memref<1x1x512x128xbf16, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x256x128xbf16>
    %13 = "stable_mosaic.vector.shape_cast"(%12) : (vector<1x1x256x128xbf16>) -> vector<256x128xbf16>
    %14 = "stable_mosaic.tpu.iota"() {dimensions = array<i32: 1>} : () -> vector<1x256xi32>
    %15 = "stable_mosaic.vector.shape_cast"(%14) : (vector<1x256xi32>) -> vector<256xi32>
    %16 = "stable_mosaic.vector.broadcast"(%1) : (i32) -> vector<256xi32>
    %17 = "stable_mosaic.arith.addi"(%16, %15) {overflowFlags = #arith.overflow<none>} : (vector<256xi32>, vector<256xi32>) -> vector<256xi32>
    %18 = "stable_mosaic.arith.constant"() {value = 256 : i32} : () -> i32
    %19 = "stable_mosaic.arith.addi"(%1, %18) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %20 = "stable_mosaic.tpu.iota"() {dimensions = array<i32: 1>} : () -> vector<1x256xi32>
    %21 = "stable_mosaic.vector.shape_cast"(%20) : (vector<1x256xi32>) -> vector<256xi32>
    %22 = "stable_mosaic.vector.broadcast"(%19) : (i32) -> vector<256xi32>
    %23 = "stable_mosaic.arith.addi"(%22, %21) {overflowFlags = #arith.overflow<none>} : (vector<256xi32>, vector<256xi32>) -> vector<256xi32>
    %24 = "stable_mosaic.arith.constant"() {value = 512 : i32} : () -> i32
    %25 = "stable_mosaic.arith.addi"(%1, %24) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %26 = "stable_mosaic.arith.constant"() {value = 1023 : i32} : () -> i32
    %27 = "stable_mosaic.arith.addi"(%25, %26) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %28 = "stable_mosaic.arith.constant"() {value = 1024 : i32} : () -> i32
    %29 = "stable_mosaic.arith.divsi"(%27, %28) : (i32, i32) -> i32
    %30 = "stable_mosaic.arith.constant"() {value = 8 : i32} : () -> i32
    %31 = "stable_mosaic.arith.minsi"(%30, %29) : (i32, i32) -> i32
    %32 = "stable_mosaic.arith.constant"() {value = 0xFF800000 : f32} : () -> f32
    %33 = "stable_mosaic.vector.broadcast"(%32) : (f32) -> vector<256xf32>
    %34 = "stable_mosaic.arith.constant"() {value = 0.000000e+00 : f32} : () -> f32
    %35 = "stable_mosaic.vector.broadcast"(%34) : (f32) -> vector<256xf32>
    %36 = "stable_mosaic.arith.constant"() {value = 0.000000e+00 : f32} : () -> f32
    %37 = "stable_mosaic.vector.broadcast"(%36) : (f32) -> vector<256x128xf32>
    %38 = "stable_mosaic.arith.constant"() {value = 0xFF800000 : f32} : () -> f32
    %39 = "stable_mosaic.vector.broadcast"(%38) : (f32) -> vector<256xf32>
    %40 = "stable_mosaic.arith.constant"() {value = 0.000000e+00 : f32} : () -> f32
    %41 = "stable_mosaic.vector.broadcast"(%40) : (f32) -> vector<256xf32>
    %42 = "stable_mosaic.arith.constant"() {value = 0.000000e+00 : f32} : () -> f32
    %43 = "stable_mosaic.vector.broadcast"(%42) : (f32) -> vector<256x128xf32>
    %44 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %45 = "stable_mosaic.arith.subi"(%31, %44) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %46 = "stable_mosaic.arith.addi"(%44, %45) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %47 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %48:6 = "stable_mosaic.scf.for"(%44, %46, %47, %33, %35, %37, %39, %41, %43) ({
    ^bb0(%arg7: i32, %arg8: vector<256xf32>, %arg9: vector<256xf32>, %arg10: vector<256x128xf32>, %arg11: vector<256xf32>, %arg12: vector<256xf32>, %arg13: vector<256x128xf32>):
      %72 = "stable_mosaic.arith.constant"() {value = 1024 : i32} : () -> i32
      %73 = "stable_mosaic.arith.muli"(%arg7, %72) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
      %74 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %75 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %76 = "stable_mosaic.arith.index_cast"(%73) : (i32) -> index
      %77 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %78 = "stable_mosaic.vector.load"(%arg4, %74, %75, %76, %77) : (memref<1x1x8192x128xbf16, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x1024x128xbf16>
      %79 = "stable_mosaic.vector.shape_cast"(%78) : (vector<1x1x1024x128xbf16>) -> vector<1024x128xbf16>
      %80 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %81 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %82 = "stable_mosaic.arith.index_cast"(%73) : (i32) -> index
      %83 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %84 = "stable_mosaic.vector.load"(%arg5, %80, %81, %82, %83) : (memref<1x1x8192x128xbf16, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x1024x128xbf16>
      %85 = "stable_mosaic.vector.shape_cast"(%84) : (vector<1x1x1024x128xbf16>) -> vector<1024x128xbf16>
      %86 = "stable_mosaic.tpu.iota"() {dimensions = array<i32: 1>} : () -> vector<1x1024xi32>
      %87 = "stable_mosaic.vector.shape_cast"(%86) : (vector<1x1024xi32>) -> vector<1024xi32>
      %88 = "stable_mosaic.vector.broadcast"(%73) : (i32) -> vector<1024xi32>
      %89 = "stable_mosaic.arith.addi"(%88, %87) {overflowFlags = #arith.overflow<none>} : (vector<1024xi32>, vector<1024xi32>) -> vector<1024xi32>
      %90 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<256x1024xf32>} : () -> vector<256x1024xf32>
      %91 = "stable_mosaic.tpu.matmul"(%7, %79, %90) {dimension_numbers = #tpu.dot_dimension_numbers<[1], [1], [0], [0], [0, 0, 1, 0], [], []>, transpose_lhs = false, transpose_lhs_hint = false, transpose_rhs = false} : (vector<256x128xbf16>, vector<1024x128xbf16>, vector<256x1024xf32>) -> vector<256x1024xf32>
      %92 = "stable_mosaic.arith.constant"() {value = 0.0883883461 : f32} : () -> f32
      %93 = "stable_mosaic.vector.broadcast"(%92) : (f32) -> vector<256x1024xf32>
      %94 = "stable_mosaic.arith.mulf"(%91, %93) {fastmath = #arith.fastmath<none>} : (vector<256x1024xf32>, vector<256x1024xf32>) -> vector<256x1024xf32>
      %95 = "stable_mosaic.vector.shape_cast"(%89) : (vector<1024xi32>) -> vector<1x1024xi32>
      %96 = "stable_mosaic.vector.shape_cast"(%17) : (vector<256xi32>) -> vector<256x1xi32>
      %97 = "stable_mosaic.vector.broadcast"(%95) : (vector<1x1024xi32>) -> vector<256x1024xi32>
      %98 = "stable_mosaic.vector.broadcast"(%96) : (vector<256x1xi32>) -> vector<256x1024xi32>
      %99 = "stable_mosaic.arith.cmpi"(%97, %98) {predicate = 3 : i64} : (vector<256x1024xi32>, vector<256x1024xi32>) -> vector<256x1024xi1>
      %100 = "stable_mosaic.arith.constant"() {value = 0xFF800000 : f32} : () -> f32
      %101 = "stable_mosaic.vector.broadcast"(%100) : (f32) -> vector<256x1024xf32>
      %102 = "stable_mosaic.arith.select"(%99, %94, %101) : (vector<256x1024xi1>, vector<256x1024xf32>, vector<256x1024xf32>) -> vector<256x1024xf32>
      %103 = "stable_mosaic.arith.constant"() {value = dense<0xFF800000> : vector<256xf32>} : () -> vector<256xf32>
      %104 = "stable_mosaic.vector.multi_reduction"(%102, %103) {fastmath = #arith.fastmath<none>, kind = #vector.kind<maximumf>, reduction_dims = array<i64: 1>} : (vector<256x1024xf32>, vector<256xf32>) -> vector<256xf32>
      %105 = "stable_mosaic.arith.maximumf"(%arg8, %104) {fastmath = #arith.fastmath<none>} : (vector<256xf32>, vector<256xf32>) -> vector<256xf32>
      %106 = "stable_mosaic.vector.shape_cast"(%105) : (vector<256xf32>) -> vector<256x1xf32>
      %107 = "stable_mosaic.vector.broadcast"(%106) : (vector<256x1xf32>) -> vector<256x1024xf32>
      %108 = "stable_mosaic.arith.subf"(%102, %107) {fastmath = #arith.fastmath<none>} : (vector<256x1024xf32>, vector<256x1024xf32>) -> vector<256x1024xf32>
      %109 = "stable_mosaic.math.exp"(%108) {fastmath = #arith.fastmath<none>} : (vector<256x1024xf32>) -> vector<256x1024xf32>
      %110 = "stable_mosaic.arith.subf"(%arg8, %105) {fastmath = #arith.fastmath<none>} : (vector<256xf32>, vector<256xf32>) -> vector<256xf32>
      %111 = "stable_mosaic.math.exp"(%110) {fastmath = #arith.fastmath<none>} : (vector<256xf32>) -> vector<256xf32>
      %112 = "stable_mosaic.arith.mulf"(%111, %arg9) {fastmath = #arith.fastmath<none>} : (vector<256xf32>, vector<256xf32>) -> vector<256xf32>
      %113 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<256xf32>} : () -> vector<256xf32>
      %114 = "stable_mosaic.vector.multi_reduction"(%109, %113) {fastmath = #arith.fastmath<none>, kind = #vector.kind<add>, reduction_dims = array<i64: 1>} : (vector<256x1024xf32>, vector<256xf32>) -> vector<256xf32>
      %115 = "stable_mosaic.arith.addf"(%112, %114) {fastmath = #arith.fastmath<none>} : (vector<256xf32>, vector<256xf32>) -> vector<256xf32>
      %116 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<256x1024xf32>} : () -> vector<256x1024xf32>
      %117 = "stable_mosaic.tpu.matmul"(%13, %79, %116) {dimension_numbers = #tpu.dot_dimension_numbers<[1], [1], [0], [0], [0, 0, 1, 0], [], []>, transpose_lhs = false, transpose_lhs_hint = false, transpose_rhs = false} : (vector<256x128xbf16>, vector<1024x128xbf16>, vector<256x1024xf32>) -> vector<256x1024xf32>
      %118 = "stable_mosaic.arith.constant"() {value = 0.0883883461 : f32} : () -> f32
      %119 = "stable_mosaic.vector.broadcast"(%118) : (f32) -> vector<256x1024xf32>
      %120 = "stable_mosaic.arith.mulf"(%117, %119) {fastmath = #arith.fastmath<none>} : (vector<256x1024xf32>, vector<256x1024xf32>) -> vector<256x1024xf32>
      %121 = "stable_mosaic.vector.shape_cast"(%89) : (vector<1024xi32>) -> vector<1x1024xi32>
      %122 = "stable_mosaic.vector.shape_cast"(%23) : (vector<256xi32>) -> vector<256x1xi32>
      %123 = "stable_mosaic.vector.broadcast"(%121) : (vector<1x1024xi32>) -> vector<256x1024xi32>
      %124 = "stable_mosaic.vector.broadcast"(%122) : (vector<256x1xi32>) -> vector<256x1024xi32>
      %125 = "stable_mosaic.arith.cmpi"(%123, %124) {predicate = 3 : i64} : (vector<256x1024xi32>, vector<256x1024xi32>) -> vector<256x1024xi1>
      %126 = "stable_mosaic.arith.constant"() {value = 0xFF800000 : f32} : () -> f32
      %127 = "stable_mosaic.vector.broadcast"(%126) : (f32) -> vector<256x1024xf32>
      %128 = "stable_mosaic.arith.select"(%125, %120, %127) : (vector<256x1024xi1>, vector<256x1024xf32>, vector<256x1024xf32>) -> vector<256x1024xf32>
      %129 = "stable_mosaic.arith.constant"() {value = dense<0xFF800000> : vector<256xf32>} : () -> vector<256xf32>
      %130 = "stable_mosaic.vector.multi_reduction"(%128, %129) {fastmath = #arith.fastmath<none>, kind = #vector.kind<maximumf>, reduction_dims = array<i64: 1>} : (vector<256x1024xf32>, vector<256xf32>) -> vector<256xf32>
      %131 = "stable_mosaic.arith.maximumf"(%arg11, %130) {fastmath = #arith.fastmath<none>} : (vector<256xf32>, vector<256xf32>) -> vector<256xf32>
      %132 = "stable_mosaic.vector.shape_cast"(%131) : (vector<256xf32>) -> vector<256x1xf32>
      %133 = "stable_mosaic.vector.broadcast"(%132) : (vector<256x1xf32>) -> vector<256x1024xf32>
      %134 = "stable_mosaic.arith.subf"(%128, %133) {fastmath = #arith.fastmath<none>} : (vector<256x1024xf32>, vector<256x1024xf32>) -> vector<256x1024xf32>
      %135 = "stable_mosaic.math.exp"(%134) {fastmath = #arith.fastmath<none>} : (vector<256x1024xf32>) -> vector<256x1024xf32>
      %136 = "stable_mosaic.arith.subf"(%arg11, %131) {fastmath = #arith.fastmath<none>} : (vector<256xf32>, vector<256xf32>) -> vector<256xf32>
      %137 = "stable_mosaic.math.exp"(%136) {fastmath = #arith.fastmath<none>} : (vector<256xf32>) -> vector<256xf32>
      %138 = "stable_mosaic.arith.mulf"(%137, %arg12) {fastmath = #arith.fastmath<none>} : (vector<256xf32>, vector<256xf32>) -> vector<256xf32>
      %139 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<256xf32>} : () -> vector<256xf32>
      %140 = "stable_mosaic.vector.multi_reduction"(%135, %139) {fastmath = #arith.fastmath<none>, kind = #vector.kind<add>, reduction_dims = array<i64: 1>} : (vector<256x1024xf32>, vector<256xf32>) -> vector<256xf32>
      %141 = "stable_mosaic.arith.addf"(%138, %140) {fastmath = #arith.fastmath<none>} : (vector<256xf32>, vector<256xf32>) -> vector<256xf32>
      %142 = "stable_mosaic.arith.truncf"(%109) : (vector<256x1024xf32>) -> vector<256x1024xbf16>
      %143 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<256x128xf32>} : () -> vector<256x128xf32>
      %144 = "stable_mosaic.tpu.matmul"(%142, %85, %143) {dimension_numbers = #tpu.dot_dimension_numbers<[1], [0], [0], [1], [0, 0, 1, 1], [], []>, transpose_lhs = false, transpose_lhs_hint = false, transpose_rhs = false} : (vector<256x1024xbf16>, vector<1024x128xbf16>, vector<256x128xf32>) -> vector<256x128xf32>
      %145 = "stable_mosaic.vector.shape_cast"(%111) : (vector<256xf32>) -> vector<256x1xf32>
      %146 = "stable_mosaic.vector.broadcast"(%145) : (vector<256x1xf32>) -> vector<256x128xf32>
      %147 = "stable_mosaic.arith.mulf"(%146, %arg10) {fastmath = #arith.fastmath<none>} : (vector<256x128xf32>, vector<256x128xf32>) -> vector<256x128xf32>
      %148 = "stable_mosaic.arith.addf"(%147, %144) {fastmath = #arith.fastmath<none>} : (vector<256x128xf32>, vector<256x128xf32>) -> vector<256x128xf32>
      %149 = "stable_mosaic.arith.truncf"(%135) : (vector<256x1024xf32>) -> vector<256x1024xbf16>
      %150 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<256x128xf32>} : () -> vector<256x128xf32>
      %151 = "stable_mosaic.tpu.matmul"(%149, %85, %150) {dimension_numbers = #tpu.dot_dimension_numbers<[1], [0], [0], [1], [0, 0, 1, 1], [], []>, transpose_lhs = false, transpose_lhs_hint = false, transpose_rhs = false} : (vector<256x1024xbf16>, vector<1024x128xbf16>, vector<256x128xf32>) -> vector<256x128xf32>
      %152 = "stable_mosaic.vector.shape_cast"(%137) : (vector<256xf32>) -> vector<256x1xf32>
      %153 = "stable_mosaic.vector.broadcast"(%152) : (vector<256x1xf32>) -> vector<256x128xf32>
      %154 = "stable_mosaic.arith.mulf"(%153, %arg13) {fastmath = #arith.fastmath<none>} : (vector<256x128xf32>, vector<256x128xf32>) -> vector<256x128xf32>
      %155 = "stable_mosaic.arith.addf"(%154, %151) {fastmath = #arith.fastmath<none>} : (vector<256x128xf32>, vector<256x128xf32>) -> vector<256x128xf32>
      "stable_mosaic.scf.yield"(%105, %115, %148, %131, %141, %155) : (vector<256xf32>, vector<256xf32>, vector<256x128xf32>, vector<256xf32>, vector<256xf32>, vector<256x128xf32>) -> ()
    }) : (i32, i32, i32, vector<256xf32>, vector<256xf32>, vector<256x128xf32>, vector<256xf32>, vector<256xf32>, vector<256x128xf32>) -> (vector<256xf32>, vector<256xf32>, vector<256x128xf32>, vector<256xf32>, vector<256xf32>, vector<256x128xf32>)
    %49 = "stable_mosaic.arith.maxsi"(%44, %31) : (i32, i32) -> i32
    %50 = "stable_mosaic.vector.shape_cast"(%48#1) : (vector<256xf32>) -> vector<256x1xf32>
    %51 = "stable_mosaic.vector.broadcast"(%50) : (vector<256x1xf32>) -> vector<256x128xf32>
    %52 = "stable_mosaic.arith.divf"(%48#2, %51) {fastmath = #arith.fastmath<none>} : (vector<256x128xf32>, vector<256x128xf32>) -> vector<256x128xf32>
    %53 = "stable_mosaic.arith.truncf"(%52) : (vector<256x128xf32>) -> vector<256x128xbf16>
    %54 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %55 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %56 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %57 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %58 = "stable_mosaic.vector.load"(%arg6, %54, %55, %56, %57) : (memref<1x1x512x128xbf16, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x256x128xbf16>
    %59 = "stable_mosaic.vector.shape_cast"(%58) : (vector<1x1x256x128xbf16>) -> vector<256x128xbf16>
    %60 = "stable_mosaic.vector.shape_cast"(%53) : (vector<256x128xbf16>) -> vector<1x1x256x128xbf16>
    "stable_mosaic.tpu.vector_store"(%60, %arg6, %54, %55, %56, %57) {add = false, operandSegmentSizes = array<i32: 1, 1, 4, 0>, strides = array<i32>} : (vector<1x1x256x128xbf16>, memref<1x1x512x128xbf16, #tpu.memory_space<vmem>>, index, index, index, index) -> ()
    %61 = "stable_mosaic.vector.shape_cast"(%48#4) : (vector<256xf32>) -> vector<256x1xf32>
    %62 = "stable_mosaic.vector.broadcast"(%61) : (vector<256x1xf32>) -> vector<256x128xf32>
    %63 = "stable_mosaic.arith.divf"(%48#5, %62) {fastmath = #arith.fastmath<none>} : (vector<256x128xf32>, vector<256x128xf32>) -> vector<256x128xf32>
    %64 = "stable_mosaic.arith.truncf"(%63) : (vector<256x128xf32>) -> vector<256x128xbf16>
    %65 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %66 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %67 = "stable_mosaic.arith.constant"() {value = 256 : index} : () -> index
    %68 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %69 = "stable_mosaic.vector.load"(%arg6, %65, %66, %67, %68) : (memref<1x1x512x128xbf16, #tpu.memory_space<vmem>>, index, index, index, index) -> vector<1x1x256x128xbf16>
    %70 = "stable_mosaic.vector.shape_cast"(%69) : (vector<1x1x256x128xbf16>) -> vector<256x128xbf16>
    %71 = "stable_mosaic.vector.shape_cast"(%64) : (vector<256x128xbf16>) -> vector<1x1x256x128xbf16>
    "stable_mosaic.tpu.vector_store"(%71, %arg6, %65, %66, %67, %68) {add = false, operandSegmentSizes = array<i32: 1, 1, 4, 0>, strides = array<i32>} : (vector<1x1x256x128xbf16>, memref<1x1x512x128xbf16, #tpu.memory_space<vmem>>, index, index, index, index) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [#tpu.dimension_semantics<parallel>, #tpu.dimension_semantics<parallel>, #tpu.dimension_semantics<parallel>], function_type = (i32, i32, i32, memref<1x1x512x128xbf16, #tpu.memory_space<vmem>>, memref<1x1x8192x128xbf16, #tpu.memory_space<vmem>>, memref<1x1x8192x128xbf16, #tpu.memory_space<vmem>>, memref<1x1x512x128xbf16, #tpu.memory_space<vmem>>) -> (), iteration_bounds = array<i64: 1, 96, 16>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, sym_name = "rpa_q_subchunks_full_kv_probe", tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @transform_0, window_bounds = array<i64: 1, 1, 512, 128>}, {transform_indices = @transform_1, window_bounds = array<i64: 1, 1, 8192, 128>}, {transform_indices = @transform_2, window_bounds = array<i64: 1, 1, 8192, 128>}, {transform_indices = @transform_3, window_bounds = array<i64: 1, 1, 512, 128>}]} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: i32, %arg1: i32, %arg2: i32):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %1 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%arg0, %arg1, %arg2, %0) : (i32, i32, i32, i32) -> ()
  }) {function_type = (i32, i32, i32) -> (i32, i32, i32, i32), sym_name = "transform_0"} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: i32, %arg1: i32, %arg2: i32):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %1 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %2 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%arg0, %arg1, %0, %1) : (i32, i32, i32, i32) -> ()
  }) {function_type = (i32, i32, i32) -> (i32, i32, i32, i32), sym_name = "transform_1"} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: i32, %arg1: i32, %arg2: i32):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %1 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %2 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%arg0, %arg1, %0, %1) : (i32, i32, i32, i32) -> ()
  }) {function_type = (i32, i32, i32) -> (i32, i32, i32, i32), sym_name = "transform_2"} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: i32, %arg1: i32, %arg2: i32):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %1 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%arg0, %arg1, %arg2, %0) : (i32, i32, i32, i32) -> ()
  }) {function_type = (i32, i32, i32) -> (i32, i32, i32, i32), sym_name = "transform_3"} : () -> ()
}
