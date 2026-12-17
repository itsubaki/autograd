package tensor_test

import (
	"fmt"
	"slices"
	"testing"

	"github.com/itsubaki/autograd/math"
	"github.com/itsubaki/autograd/rand"
	"github.com/itsubaki/autograd/tensor"
)

func BenchmarkTransposeView(b *testing.B) {
	rows, cols := 1024, 1024
	data := make([]float32, rows*cols)
	t := tensor.New([]int{cols, rows}, data)

	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		_ = tensor.Transpose(t, 1, 0)
	}
}

func BenchmarkTransposeMemCopy(b *testing.B) {
	transpose := func(m [][]float32) [][]float32 {
		rows, cols := len(m), len(m[0])

		dst := make([][]float32, cols)
		for i := range dst {
			dst[i] = make([]float32, rows)
		}

		for i := range cols {
			for j := range rows {
				dst[i][j] = m[j][i]
			}
		}

		return dst
	}

	rows, cols := 1024, 1024
	m := make([][]float32, cols)
	for i := range cols {
		m[i] = make([]float32, rows)
	}

	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		_ = transpose(m)
	}
}

func Example() {
	v := tensor.Zeros[float32](2, 3)

	v.Set([]int{0, 0}, 1.5)
	v.Set([]int{0, 1}, 2.5)
	v.Set([]int{0, 2}, 3.5)
	v.Set([]int{1, 0}, 4.5)
	v.Set([]int{1, 1}, 5.5)
	v.Set([]int{1, 2}, 6.5)

	fmt.Println(v.At(0, 0), v.At(0, 1), v.At(0, 2))
	fmt.Println(v.At(1, 0), v.At(1, 1), v.At(1, 2))

	// Output:
	// 1.5 2.5 3.5
	// 4.5 5.5 6.5
}

func ExampleTensor_Set() {
	v := tensor.New([]int{2, 3}, []int{
		1, 2, 3,
		4, 5, 6,
	})

	w := tensor.Transpose(v)
	w = tensor.Contiguous(w)
	w.Set([]int{1, 1}, 10)

	for _, row := range w.Seq2() {
		fmt.Println(row)
	}

	// Output:
	// [1 4]
	// [2 10]
	// [3 6]
}

func ExampleFull() {
	v := tensor.Full[float32]([]int{2, 3}, 3.14)
	for _, row := range v.Seq2() {
		fmt.Println(row)
	}

	// Output:
	// [3.14 3.14 3.14]
	// [3.14 3.14 3.14]
}

func ExampleOnes() {
	v := tensor.Ones[int](2, 3)
	for _, row := range v.Seq2() {
		fmt.Println(row)
	}

	// Output:
	// [1 1 1]
	// [1 1 1]
}

func ExampleZerosLike() {
	v := tensor.New([]int{2, 3}, []int{
		1, 2, 3,
		4, 5, 6,
	})

	w := tensor.ZerosLike(v)
	for _, row := range w.Seq2() {
		fmt.Println(row)
	}

	// Output:
	// [0 0 0]
	// [0 0 0]
}

func ExampleOnesLike() {
	v := tensor.Zeros[int](2, 3)

	w := tensor.OnesLike(v)
	for _, row := range w.Seq2() {
		fmt.Println(row)
	}

	// Output:
	// [1 1 1]
	// [1 1 1]
}

func ExampleRand() {
	v := tensor.Rand([]int{2, 3})
	fmt.Println(v.Shape)

	// Output:
	// [2 3]
}

func ExampleRandn() {
	v := tensor.Randn([]int{2, 3})
	fmt.Println(v.Shape)

	// Output:
	// [2 3]
}

func ExampleNormal() {
	v := tensor.Normal([]int{2, 3}, 0, 1)
	fmt.Println(v.Shape)

	// Output:
	// [2 3]
}

func ExampleArange() {
	v := tensor.Arange(-5, 5)
	fmt.Println(v.Shape)
	fmt.Println(v.Data)

	// Output:
	// [10]
	// [-5 -4 -3 -2 -1 0 1 2 3 4]
}

func ExampleLinspace() {
	v := tensor.Linspace(0, 1, 5)
	fmt.Println(v.Shape)
	fmt.Println(v.Data)

	// Output:
	// [5]
	// [0 0.25 0.5 0.75 1]
}

func ExampleIdentity() {
	v := tensor.Identity[int](3, 5)
	for _, row := range v.Seq2() {
		fmt.Println(row)
	}

	// Output:
	// [1 0 0 0 0]
	// [0 1 0 0 0]
	// [0 0 1 0 0]
}

func ExampleEye() {
	v := tensor.Eye[int](3)
	for _, row := range v.Seq2() {
		fmt.Println(row)
	}

	// Output:
	// [1 0 0]
	// [0 1 0]
	// [0 0 1]
}

func ExampleReshape() {
	v := tensor.New([]int{2, 2}, []int{
		1, 2,
		3, 4,
	})

	w := tensor.Reshape(v, 1, 4)
	fmt.Println(w.Shape)
	fmt.Println(w.Stride)
	fmt.Println(w.Data)
	fmt.Println(tensor.IsContiguous(w))

	w.Set([]int{0, 3}, 10)
	fmt.Println(w.Shape)
	fmt.Println(w.Stride)
	fmt.Println(w.Data)
	fmt.Println(tensor.IsContiguous(w))

	for i := range v.Data {
		if &v.Data[i] != &w.Data[i] {
			panic("reshape is not view")
		}
	}

	for _, indices := range [][]int{
		{0, 0}, {0, 1}, {0, 2}, {0, 3},
	} {
		fmt.Println(w.At(indices...))
	}

	// Output:
	// [1 4]
	// [4 1]
	// [1 2 3 4]
	// true
	// [1 4]
	// [4 1]
	// [1 2 3 10]
	// true
	// 1
	// 2
	// 3
	// 10
}

func ExampleReshape_notcontiguous() {
	v := tensor.New([]int{2, 3}, []int{
		1, 2, 3,
		4, 5, 6,
	})

	w := tensor.Transpose(v)
	fmt.Println(w.Shape)
	fmt.Println(w.Stride)
	fmt.Println(w.Data)
	fmt.Println(tensor.IsContiguous(w))

	x := tensor.Reshape(w, 1, 6)
	fmt.Println(x.Shape)
	fmt.Println(x.Stride)
	fmt.Println(x.Data)
	fmt.Println(tensor.IsContiguous(x))

	// Output:
	// [3 2]
	// [1 3]
	// [1 2 3 4 5 6]
	// false
	// [1 6]
	// [6 1]
	// [1 4 2 5 3 6]
	// true
}

func ExampleFlatten() {
	v := tensor.New([]int{2, 2}, []int{
		1, 2,
		3, 4,
	})

	w := tensor.Flatten(v)
	fmt.Println(w.Shape)
	fmt.Println(w.Data)

	// Output:
	// [4]
	// [1 2 3 4]
}

func ExampleClone() {
	v := tensor.New([]int{2, 2}, []int{
		1, 2,
		3, 4,
	})

	w := tensor.Clone(v)
	w.Set([]int{0, 0}, 10)

	fmt.Println(w.Shape)
	fmt.Println(w.Data)

	// Output:
	// [2 2]
	// [10 2 3 4]
}

func ExampleInt() {
	v := tensor.New([]int{2, 2}, []float32{
		1.5, 2.5,
		3.5, 4.5,
	})

	w := tensor.Int(v)

	fmt.Printf("%T\n", w.Data)
	for _, row := range w.Seq2() {
		fmt.Println(row)
	}

	// Output:
	// []int
	// [1 2]
	// [3 4]
}

func ExampleFloat32() {
	v := tensor.New([]int{2, 2}, []int{
		1, 2,
		3, 4,
	})

	w := tensor.Float32(v)
	fmt.Printf("%T", w.Data)

	// Output:
	// []float32
}

func ExampleF() {
	v := tensor.New([]int{2, 2}, []int{
		1, 2,
		3, 4,
	})

	w := tensor.Transpose(v)
	w2 := tensor.F(w, func(x int) int {
		return x * x
	})

	for _, row := range w2.Seq2() {
		fmt.Println(row)
	}

	// Output:
	// [1 9]
	// [4 16]
}

func ExampleTensor_AddAt() {
	v := tensor.New([]int{2, 2}, []int{
		1, 2,
		3, 4,
	})

	v.AddAt([]int{0, 0}, 10)
	fmt.Println(v.Data)

	// Output:
	// [11 2 3 4]
}

func ExampleScatterAdd() {
	x := tensor.New([]int{3, 2}, []int{
		10, 11,
		20, 21,
		30, 31,
	})
	y := tensor.New([]int{2, 2}, []int{
		1, 2,
		3, 4,
	})

	z := tensor.ScatterAdd(x, y, 0, []int{0, 2})
	for _, row := range z.Seq2() {
		fmt.Println(row)
	}

	// Output:
	// [11 13]
	// [20 21]
	// [33 35]
}

func ExampleScatterAdd_axis1() {
	x := tensor.New([]int{3, 2}, []int{
		10, 11,
		20, 21,
		30, 31,
	})
	y := tensor.New([]int{3, 2}, []int{
		1, 2,
		2, 3,
		3, 6,
	})

	z := tensor.ScatterAdd(x, y, 1, []int{0, 0})
	for _, row := range z.Seq2() {
		fmt.Println(row)
	}

	// Output:
	// [13 11]
	// [25 21]
	// [39 31]
}

func ExampleTensor_Seq2() {
	v := tensor.New([]int{3, 2}, []int{
		10, 11,
		20, 21,
		30, 31,
	})

	for i, row := range v.Seq2() {
		fmt.Println(i, row)
	}

	// Output:
	// 0 [10 11]
	// 1 [20 21]
	// 2 [30 31]
}

func ExampleTensor_Seq2_break() {
	v := tensor.New([]int{3, 2}, []int{
		10, 11,
		20, 21,
		30, 31,
	})

	for i, row := range v.Seq2() {
		if i == 1 {
			break
		}

		fmt.Println(i, row)
	}

	// Output:
	// 0 [10 11]
}

func ExampleTake() {
	v := tensor.New([]int{3, 2}, []int{
		10, 11,
		20, 21,
		30, 31,
	})

	w := tensor.Take(v, 0, []int{0, 2})
	for _, row := range w.Seq2() {
		fmt.Println(row)
	}

	// Output:
	// [10 11]
	// [30 31]
}

func ExampleAddC() {
	v := tensor.New([]int{2, 2}, []int{
		1, 2,
		3, 4,
	})

	w := tensor.AddC(10, v)
	fmt.Println(w.Data)

	// Output:
	// [11 12 13 14]
}

func ExampleSubC() {
	v := tensor.New([]int{2, 2}, []int{
		1, 2,
		3, 4,
	})

	w := tensor.SubC(10, v)
	fmt.Println(w.Data)

	// Output:
	// [9 8 7 6]
}

func ExampleMulC() {
	v := tensor.New([]int{2, 2}, []int{
		1, 2,
		3, 4,
	})

	w := tensor.MulC(10, v)
	fmt.Println(w.Data)

	// Output:
	// [10 20 30 40]
}

func ExamplePow() {
	v := tensor.New([]int{2, 2}, []float32{
		1, 2,
		3, 4,
	})

	w := tensor.Pow(3, v)
	fmt.Println(w.Data)

	// Output:
	// [1 8 27 64]
}

func ExampleSqrt() {
	v := tensor.New([]int{2, 2}, []float32{
		1, 4,
		9, 16,
	})

	w := tensor.Sqrt(v)
	fmt.Printf("%.2f\n", w.Data)

	// Output:
	// [1.00 2.00 3.00 4.00]
}

func ExampleExp() {
	v := tensor.New([]int{2, 2}, []float32{
		1, 2,
		3, 4,
	})

	w := tensor.Exp(v)
	fmt.Printf("%.4f\n", w.Data)

	// Output:
	// [2.7183 7.3891 20.0855 54.5981]
}

func ExampleLog() {
	v := tensor.New([]int{2, 2}, []float32{
		math.Exp(0), math.Exp(1),
		math.Exp(2), math.Exp(3),
	})

	w := tensor.Log(v)
	fmt.Printf("%.4f\n", w.Data)

	// Output:
	// [0.0000 1.0000 2.0000 3.0000]
}

func ExampleSin() {
	v := tensor.New([]int{3, 2}, []float32{
		0 * math.Pi / 4, 1 * math.Pi / 4,
		2 * math.Pi / 4, 3 * math.Pi / 4,
		4 * math.Pi / 4, 5 * math.Pi / 4,
	})

	w := tensor.Sin(v)
	fmt.Printf("%.4f\n", w.Data)

	// Output:
	// [0.0000 0.7071 1.0000 0.7071 -0.0000 -0.7071]
}

func ExampleCos() {
	v := tensor.New([]int{3, 2}, []float32{
		0 * math.Pi / 4, 1 * math.Pi / 4,
		2 * math.Pi / 4, 3 * math.Pi / 4,
		4 * math.Pi / 4, 5 * math.Pi / 4,
	})

	w := tensor.Cos(v)
	fmt.Printf("%.4f\n", w.Data)

	// Output:
	// [1.0000 0.7071 -0.0000 -0.7071 -1.0000 -0.7071]
}

func ExampleTanh() {
	v := tensor.New([]int{1, 9}, []float32{
		-10, -5, -2, -1, 0, 1, 2, 5, 10,
	})

	w := tensor.Tanh(v)
	fmt.Printf("%.4f\n", w.Data)

	// Output:
	// [-1.0000 -0.9999 -0.9640 -0.7616 0.0000 0.7616 0.9640 0.9999 1.0000]
}

func ExampleAdd() {
	x := tensor.New([]int{2, 2}, []int{
		1, 2,
		3, 4,
	})
	y := tensor.New([]int{2, 2}, []int{
		10, 20,
		30, 40,
	})

	z := tensor.Add(x, y)
	fmt.Println(z.Shape)
	fmt.Println(z.Data)

	// Output:
	// [2 2]
	// [11 22 33 44]
}

func ExampleAdd_view() {
	x := tensor.New([]int{2, 2}, []int{
		1, 2,
		3, 4,
	})
	y := tensor.New([]int{1, 2}, []int{
		10, 20,
	})

	z := tensor.Add(x, y)
	fmt.Println(z.Shape)
	fmt.Println(z.Data)

	// Output:
	// [2 2]
	// [11 22 13 24]
}

func ExampleSub() {
	x := tensor.New([]int{2, 2}, []int{
		1, 2,
		3, 4,
	})
	y := tensor.New([]int{2, 2}, []int{
		10, 20,
		30, 40,
	})

	z := tensor.Sub(x, y)
	fmt.Println(z.Data)

	// Output:
	// [-9 -18 -27 -36]
}

func ExampleMul() {
	x := tensor.New([]int{2, 2}, []int{
		1, 2,
		3, 4,
	})
	y := tensor.New([]int{2, 2}, []int{
		10, 20,
		30, 40,
	})

	z := tensor.Mul(x, y)
	fmt.Println(z.Data)

	// Output:
	// [10 40 90 160]
}

func ExampleDiv() {
	x := tensor.New([]int{2, 2}, []float32{
		1, 2,
		3, 4,
	})
	y := tensor.New([]int{2, 2}, []float32{
		10, 20,
		30, 40,
	})

	z := tensor.Div(x, y)
	fmt.Printf("%.4f\n", z.Data)

	// Output:
	// [0.1000 0.1000 0.1000 0.1000]
}

func ExampleSum() {
	v := tensor.New([]int{2, 2}, []int{
		1, 2,
		3, 4,
	})

	w := tensor.Sum(v)
	fmt.Println(w.At())

	// Output:
	// 10
}

func ExampleMax() {
	v := tensor.New([]int{2, 2}, []float32{
		4, 3,
		2, 1,
	})

	w := tensor.Max(v)
	fmt.Println(w.At())

	// Output:
	// 4
}

func ExampleMax_inf() {
	v := tensor.Full([]int{2, 2}, math.Inf(-1))

	fmt.Println(tensor.Max(v).At())
	fmt.Println(tensor.Max(v, 1).Data)

	// Output:
	// -Inf
	// [-Inf -Inf]
}

func ExampleMin() {
	v := tensor.New([]int{2, 2}, []float32{
		1, 2,
		3, 4,
	})

	w := tensor.Min(v)
	fmt.Println(w.At())

	// Output:
	// 1
}

func ExampleMin_inf() {
	v := tensor.Full([]int{2, 2}, math.Inf(1))

	fmt.Println(tensor.Min(v).At())
	fmt.Println(tensor.Min(v, 1).Data)

	// Output:
	// +Inf
	// [+Inf +Inf]
}

func ExampleMean() {
	v := tensor.New([]int{2, 2}, []int{
		1, 2,
		3, 4,
	})

	w := tensor.Mean(v)
	fmt.Println(w.At())

	// Output:
	// 2.5
}

func ExampleArgmax() {
	v := tensor.New([]int{2, 4}, []int{
		1, 2, 3, 4,
		4, 3, 2, 1,
	})

	w := tensor.Argmax(v, 0)
	fmt.Println(w.Shape)
	fmt.Println(w.Data)

	// Output:
	// [4]
	// [1 1 0 0]
}

func ExampleArgmax_axisOrder() {
	v := tensor.New([]int{2, 3, 4}, []int{
		1, 9, 3, 8,
		8, 2, 7, 6,
		4, 5, 1, 9,

		4, 5, 6, 1,
		1, 9, 0, 7,
		4, 1, 8, 2,
	})

	w := tensor.Argmax(v, 0)

	fmt.Println(w.Shape)
	fmt.Println(w.Data)

	// Output:
	// [3 4]
	// [1 0 1 0 0 1 0 1 0 0 1 0]
}

func ExampleMask() {
	v := tensor.New([]int{2, 2}, []int{
		-1, 2,
		-3, 4,
	})

	w := tensor.Mask(v, func(v int) bool { return v > 0 })
	for _, row := range w.Seq2() {
		fmt.Println(row)
	}

	// Output:
	// [0 1]
	// [0 1]
}

func ExampleClip() {
	v := tensor.New([]int{2, 10}, []int{
		-3, -2, -1,
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
		11, 12, 13, 14, 15, 16,
	})

	w := tensor.Clip(v, 0, 10)
	fmt.Println(w.Shape)
	fmt.Println(w.Data)

	// Output:
	// [2 10]
	// [0 0 0 0 1 2 3 4 5 6 7 8 9 10 10 10 10 10 10 10]
}

func ExampleTranspose() {
	v := tensor.New([]int{2, 3}, []int{
		1, 2, 3,
		4, 5, 6,
	})

	w := tensor.Transpose(v)
	fmt.Println(w.Shape)
	fmt.Println(w.Stride)
	fmt.Println(w.Data)
	fmt.Println(tensor.IsContiguous(w))
	fmt.Println()

	for _, row := range w.Seq2() {
		fmt.Println(row)
	}
	fmt.Println()

	w.Set([]int{2, 1}, 10)
	for _, row := range w.Seq2() {
		fmt.Println(row)
	}

	for i := range v.Data {
		if &v.Data[i] != &w.Data[i] {
			panic("transpose is not view")
		}
	}

	// Output:
	// [3 2]
	// [1 3]
	// [1 2 3 4 5 6]
	// false
	//
	// [1 4]
	// [2 5]
	// [3 6]
	//
	// [1 4]
	// [2 5]
	// [3 10]
}

func ExampleTranspose_add() {
	v := tensor.New([]int{2, 3}, []int{
		1, 2, 3,
		4, 5, 6,
	})

	// [1, 4]
	// [2, 5]
	// [3, 6]
	x := tensor.Transpose(v, 1, 0)
	y := tensor.New([]int{3, 2}, []int{
		1, 2,
		3, 4,
		5, 6,
	})

	z := tensor.Add(x, y)
	for _, row := range z.Seq2() {
		fmt.Println(row)
	}

	// Output:
	// [2 6]
	// [5 9]
	// [8 12]
}

func ExampleFlip() {
	v := tensor.New([]int{2, 3}, []int{
		1, 2, 3,
		4, 5, 6,
	})

	w := tensor.Flip(v, 0)
	for _, row := range w.Seq2() {
		fmt.Println(row)
	}

	// Output:
	// [4 5 6]
	// [1 2 3]
}

func ExampleSqueeze() {
	v := tensor.New([]int{1, 2, 1, 3}, []int{
		1, 2, 3,
		4, 5, 6,
	})

	w := tensor.Squeeze(v)
	fmt.Println(w.Shape)
	fmt.Println(w.Data)

	// Output:
	// [2 3]
	// [1 2 3 4 5 6]
}

func ExampleUnsqueeze() {
	v := tensor.New([]int{2, 1, 3}, []int{
		1, 2, 3,
		4, 5, 6,
	})

	w := tensor.Unsqueeze(v, 0)
	fmt.Println(w.Shape)
	fmt.Println(w.Data)

	// Output:
	// [1 2 1 3]
	// [1 2 3 4 5 6]
}

func ExampleMatMul() {
	x := tensor.New([]int{2, 3}, []float32{
		1, 2, 3,
		4, 5, 6,
	})
	y := tensor.New([]int{3, 2}, []float32{
		7, 8,
		9, 10,
		11, 12,
	})

	z := tensor.MatMul(x, y)
	for _, row := range z.Seq2() {
		fmt.Println(row)
	}

	// Output:
	// [58 64]
	// [139 154]
}

func ExampleMatMul_view() {
	x := tensor.New([]int{1, 3}, []float32{
		1, 2, 3,
	})
	y := tensor.New([]int{3, 2}, []float32{
		7, 8,
		9, 10,
		11, 12,
	})

	xb := tensor.BroadcastTo(x, 2, 3)
	z := tensor.MatMul(xb, y)
	for _, row := range z.Seq2() {
		fmt.Println(row)
	}

	// Output:
	// [58 64]
	// [58 64]
}

func ExampleBroadcastTo() {
	v := tensor.New([]int{1, 2, 2}, []float32{
		1, 2,
		3, 4,
	})

	w := tensor.BroadcastTo(v, 2, 2, 2)
	fmt.Println(w.Shape)
	fmt.Println(w.Stride)
	fmt.Println(w.Data)

	fmt.Println(w.At(0, 0, 0), w.At(0, 0, 1))
	fmt.Println(w.At(0, 1, 0), w.At(0, 1, 1))

	fmt.Println(w.At(1, 0, 0), w.At(1, 0, 1))
	fmt.Println(w.At(1, 1, 0), w.At(1, 1, 1))

	for i := range v.Data {
		if &v.Data[i] != &w.Data[i] {
			panic("broadcast is not view")
		}
	}

	// Output:
	// [2 2 2]
	// [0 2 1]
	// [1 2 3 4]
	// 1 2
	// 3 4
	// 1 2
	// 3 4
}

func ExampleSumTo() {
	v := tensor.New([]int{2, 2, 2}, []float32{
		1, 2,
		3, 4,

		1, 2,
		3, 4,
	})

	w := tensor.SumTo(v, 1, 2, 2)
	for _, row := range w.Seq2() {
		fmt.Println(row)
	}

	// Output:
	// [2 4]
	// [6 8]
}

func ExampleConcat() {
	x := []*tensor.Tensor[int]{
		tensor.New([]int{2, 2}, []int{
			1, 2,
			3, 4,
		}),
		tensor.New([]int{2, 2}, []int{
			5, 6,
			7, 8,
		}),
	}

	y := tensor.Concat(x, 1)
	for _, row := range y.Seq2() {
		fmt.Println(row)
	}

	// Output:
	// [1 2 5 6]
	// [3 4 7 8]
}

func ExampleStack() {
	x := []*tensor.Tensor[int]{
		tensor.New([]int{2, 2}, []int{
			1, 2,
			3, 4,
		}),
		tensor.New([]int{2, 2}, []int{
			5, 6,
			7, 8,
		}),
	}

	y := tensor.Stack(x, 0)

	fmt.Println(y.Shape)
	fmt.Println(y.Data)

	// Output:
	// [2 2 2]
	// [1 2 3 4 5 6 7 8]
}

func ExampleSplit() {
	v := tensor.New([]int{2, 4}, []int{
		1, 2, 3, 4,
		5, 6, 7, 8,
	})

	w := tensor.Split(v, []int{1, 1}, 0)
	fmt.Println(len(w), w[0].Shape, w[1].Shape)

	for _, row := range w[0].Seq2() {
		fmt.Println(row)
	}

	for _, row := range w[1].Seq2() {
		fmt.Println(row)
	}

	// Output:
	// 2 [1 4] [1 4]
	// [1 2 3 4]
	// [5 6 7 8]
}

func ExampleTile() {
	v := tensor.New([]int{2, 2}, []int{
		1, 2,
		3, 4,
	})

	w := tensor.Tile(v, 3, 1)
	for _, row := range w.Seq2() {
		fmt.Println(row)
	}

	// Output:
	// [1 2 1 2 1 2]
	// [3 4 3 4 3 4]
}

func ExampleRepeat() {
	v := tensor.New([]int{2, 2}, []int{
		1, 2,
		3, 4,
	})

	w := tensor.Repeat(v, 3, 0)
	for _, row := range w.Seq2() {
		fmt.Println(row)
	}

	// Output:
	// [1 2]
	// [1 2]
	// [1 2]
	// [3 4]
	// [3 4]
	// [3 4]
}

func ExampleTril() {
	v := tensor.New([]int{3, 3}, []int{
		1, 2, 3,
		4, 5, 6,
		7, 8, 9,
	})

	w := tensor.Tril(v)
	for _, row := range w.Seq2() {
		fmt.Println(row)
	}

	// Output:
	// [1 0 0]
	// [4 5 0]
	// [7 8 9]
}

func ExampleMaskFill() {
	v := tensor.New([]int{3, 3}, []float32{
		1, 2, 3,
		4, 5, 6,
		7, 8, 9,
	})

	w := tensor.Tril(v)
	cond := func(m float32) bool { return m == 0 }
	filled := tensor.MaskFill(v, w, cond, math.Inf(-1))

	for _, row := range filled.Seq2() {
		fmt.Printf("%.1f\n", row)
	}

	// Output:
	// [1.0 -Inf -Inf]
	// [4.0 5.0 -Inf]
	// [7.0 8.0 9.0]
}

func ExampleKeepDims() {
	fmt.Println(tensor.KeepDims([]int{2, 3, 4}, []int{1}))
	fmt.Println(tensor.KeepDims([]int{2, 3, 4}, []int{-2}))
	fmt.Println(tensor.KeepDims([]int{2, 3, 4}, []int{0, -1}))

	// Output:
	// [2 1 4]
	// [2 1 4]
	// [1 3 1]
}

func ExampleRand_nil() {
	v := tensor.Rand([]int{2, 3}, nil)
	fmt.Println(v.Shape)

	// Output:
	// [2 3]
}

func ExampleRand_seed() {
	s := rand.Const()
	v := tensor.Rand([]int{2, 3}, s)
	for _, row := range v.Seq2() {
		fmt.Printf("%.4f\n", row)
	}

	// Output:
	// [1.0000 0.9857 0.9227]
	// [0.8102 0.3055 0.6901]
}

func ExampleRandn_seed() {
	s := rand.Const()
	v := tensor.Randn([]int{2, 3}, s)
	for _, row := range v.Seq2() {
		fmt.Printf("%.4f\n", row)
	}

	// Output:
	// [0.5665 -0.6124 0.5899]
	// [-0.3678 1.0920 -0.4438]
}

func ExampleIsClose() {
	x := tensor.New([]int{2, 2}, []float32{
		1.0, 2.0,
		3.0, 4.0,
	})
	y := tensor.New([]int{2, 2}, []float32{
		1.0, 2.0,
		3.0, 5.0,
	})

	fmt.Println(tensor.IsCloseAll(x, x))
	fmt.Println(tensor.IsCloseAll(x, y, 0.0))
	fmt.Println(tensor.IsCloseAll(x, y, 0.0, 1.0))

	// Output:
	// true
	// false
	// true
}

func ExampleIsClose_infinity() {
	x := tensor.New([]int{3}, []float32{math.Inf(1), math.Inf(-1), 1})
	y := tensor.New([]int{3}, []float32{math.Inf(1), math.Inf(1), math.Inf(1)})

	fmt.Println(tensor.IsClose(x, y).Data)
	fmt.Println(tensor.IsCloseAll(x, y))

	// Output:
	// [1 0 0]
	// false
}

func ExampleIsContiguous() {
	v := tensor.New([]int{2, 3}, []int{
		1, 2, 3,
		4, 5, 6,
	})
	fmt.Println(tensor.IsContiguous(v))

	w := tensor.BroadcastTo(v, 2, 2, 3)
	fmt.Println(tensor.IsContiguous(w))

	// Output:
	// true
	// false
}

func ExampleF2() {
	x := tensor.Scalar[float32](1.0)
	y := tensor.Scalar[float32](2.0)

	z := tensor.F2(x, y, func(a, b float32) float32 {
		return a + b
	})

	for _, v := range z.Seq2() {
		fmt.Println(v)
	}

	// Output:
	// [3]
}

func ExampleArange_invalid() {
	defer func() {
		if r := recover(); r != nil {
			fmt.Println(r)
			return
		}

		panic("unexpected panic for index")
	}()

	_ = tensor.Arange(0, 10, 0)
	panic("unreachable")

	// Output:
	// step is zero
}

func ExampleLinspace_invalid() {
	defer func() {
		if r := recover(); r != nil {
			fmt.Println(r)
			return
		}

		panic("unexpected panic for index")
	}()

	_ = tensor.Linspace(0, 1, 1)
	panic("unreachable")

	// Output:
	// n is less than 2
}

func ExampleMatMul_invalid() {
	defer func() {
		if r := recover(); r != nil {
			fmt.Println(r)
			return
		}

		panic("unexpected panic for index")
	}()

	x := tensor.New([]int{2, 2, 2}, []float32{
		1, 2,
		4, 5,

		6, 7,
		8, 9,
	})
	y := tensor.New([]int{2, 3, 2}, []float32{
		7, 8,
		9, 10,
		11, 12,

		13, 14,
		15, 16,
		17, 18,
	})

	_ = tensor.MatMul(x, y)
	panic("unreachable")

	// Output:
	// shapes [2 2 2] and [2 3 2] are not aligned for matmul
}

func TestArange(t *testing.T) {
	cases := []struct {
		start, stop, step int
		want              *tensor.Tensor[int]
	}{
		{
			start: 0,
			stop:  10,
			step:  1,
			want: tensor.New([]int{10}, []int{
				0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
			}),
		},
		{
			start: -10,
			stop:  10,
			step:  2,
			want: tensor.New([]int{10}, []int{
				-10, -8, -6, -4, -2, 0, 2, 4, 6, 8,
			}),
		},
		{
			start: 5,
			stop:  0,
			step:  -1,
			want: tensor.New([]int{5}, []int{
				5, 4, 3, 2, 1,
			}),
		},
	}

	for _, c := range cases {
		got := tensor.Arange(c.start, c.stop, c.step)
		if !tensor.EqualAll(got, c.want) {
			t.Errorf("got=%v, want=%v", got.Data, c.want.Data)
		}
	}
}

func TestArange_f64(t *testing.T) {
	cases := []struct {
		start, stop, step float32
		want              *tensor.Tensor[float32]
	}{
		{
			start: 1.2,
			stop:  5.2,
			step:  0.5,
			want: tensor.New([]int{8}, []float32{
				1.2, 1.7, 2.2, 2.7, 3.2, 3.7, 4.2, 4.7,
			}),
		},
		{
			start: 1.0,
			stop:  -1.0,
			step:  -0.3,
			want: tensor.New([]int{7}, []float32{
				1.0, 0.7, 0.4, 0.1, -0.2, -0.5, -0.8,
			}),
		},
	}

	for _, c := range cases {
		got := tensor.Arange(c.start, c.stop, c.step)
		if !tensor.IsCloseAll(got, c.want) {
			t.Errorf("got=%v, want=%v", got.Data, c.want.Data)
		}
	}
}

func TestReshape(t *testing.T) {
	cases := []struct {
		v     *tensor.Tensor[int]
		shape []int
		want  *tensor.Tensor[int]
	}{
		{
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			shape: []int{3, 2},
			want: tensor.New([]int{3, 2}, []int{
				1, 2,
				3, 4,
				5, 6,
			}),
		},
		{
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			shape: []int{6},
			want: tensor.New([]int{6}, []int{
				1, 2, 3, 4, 5, 6,
			}),
		},
		{
			v: tensor.New([]int{2, 2, 3}, []int{
				1, 2, 3,
				4, 5, 6,

				7, 8, 9,
				10, 11, 12,
			}),
			shape: []int{-1, 3},
			want: tensor.New([]int{4, 3}, []int{
				1, 2, 3,
				4, 5, 6,
				7, 8, 9,
				10, 11, 12,
			}),
		},
	}

	for _, c := range cases {
		got := tensor.Reshape(c.v, c.shape...)
		if !tensor.EqualAll(got, c.want) {
			t.Errorf("got=%v, want=%v", got.Data, c.want.Data)
		}
	}
}

func TestAdd(t *testing.T) {
	cases := []struct {
		x, y *tensor.Tensor[int]
		z    *tensor.Tensor[int]
	}{
		{
			// broadcast axis 0
			x: tensor.New([]int{1, 2}, []int{
				1, 2,
			}),
			y: tensor.New([]int{2, 2}, []int{
				10, 20,
				30, 40,
			}),
			z: tensor.New([]int{2, 2}, []int{
				11, 22,
				31, 42,
			}),
		},
		{
			// broadcast axis 1
			x: tensor.New([]int{2, 1}, []int{
				1,
				2,
			}),
			y: tensor.New([]int{2, 2}, []int{
				10, 20,
				30, 40,
			}),
			z: tensor.New([]int{2, 2}, []int{
				11, 21,
				32, 42,
			}),
		},
	}

	for _, c := range cases {
		got := tensor.Add(c.x, c.y)
		if !tensor.EqualAll(got, c.z) {
			t.Errorf("got=%v, want=%v", got.Data, c.z.Data)
		}
	}
}

func TestSum(t *testing.T) {
	cases := []struct {
		v    *tensor.Tensor[int]
		axes []int
		want *tensor.Tensor[int]
	}{
		{
			// all
			v:    tensor.New([]int{2, 2}, []int{1, 2, 3, 4}),
			axes: []int{0, 1},
			want: tensor.New(nil, []int{10}),
		},
		{
			// axis 0
			v: tensor.New([]int{2, 2}, []int{
				1, 2,
				3, 4,
			}),
			axes: []int{0},
			want: tensor.New([]int{2}, []int{
				4, 6,
			}),
		},
		{
			// axis 1
			v: tensor.New([]int{2, 2}, []int{
				1, 2,
				3, 4,
			}),
			axes: []int{1},
			want: tensor.New([]int{2}, []int{
				3,
				7,
			}),
		},
		{
			// axis 1, 2
			v: tensor.New([]int{2, 2, 2}, []int{
				1, 2,
				3, 4,

				5, 6,
				7, 8,
			}),
			axes: []int{1, 2},
			want: tensor.New([]int{2}, []int{
				10,
				26,
			}),
		},
		{
			// axis 0,1
			v: tensor.New([]int{2, 2, 2}, []int{
				1, 2,
				3, 4,

				5, 6,
				7, 8,
			}),
			axes: []int{0, 1},
			want: tensor.New([]int{2}, []int{
				16,
				20,
			}),
		},
		{
			// axis 0,2
			v: tensor.New([]int{2, 2, 2}, []int{
				1, 2,
				3, 4,

				5, 6,
				7, 8,
			}),
			axes: []int{0, 2},
			want: tensor.New([]int{2}, []int{
				14,
				22,
			}),
		},
	}

	for _, c := range cases {
		got := tensor.Sum(c.v, c.axes...)
		if !tensor.EqualAll(got, c.want) {
			t.Errorf("got=%v, want=%v", got.Data, c.want.Data)
		}
	}
}

func TestMax(t *testing.T) {
	cases := []struct {
		v    *tensor.Tensor[float32]
		axes []int
		want *tensor.Tensor[float32]
	}{
		{
			// all
			v: tensor.New([]int{2, 2}, []float32{
				1, 2,
				3, 4,
			}),
			axes: []int{0, 1},
			want: tensor.New(nil, []float32{
				4,
			}),
		},
		{
			// axis 0
			v: tensor.New([]int{2, 3}, []float32{
				1, 3, 2,
				6, 5, 4,
			}),
			axes: []int{0},
			want: tensor.New([]int{3}, []float32{
				6, 5, 4,
			}),
		},
		{
			// axis 1
			v: tensor.New([]int{2, 3}, []float32{
				1, 3, 2,
				6, 5, 4,
			}),
			axes: []int{1},
			want: tensor.New([]int{2}, []float32{
				3, 6,
			}),
		},
	}

	for _, c := range cases {
		got := tensor.Max(c.v, c.axes...)
		if !tensor.IsCloseAll(got, c.want) {
			t.Errorf("got=%v(%v), want=%v(%v)", got.Data, got.Shape, c.want.Data, c.want.Shape)
		}
	}
}

func TestMin(t *testing.T) {
	cases := []struct {
		v    *tensor.Tensor[float32]
		axes []int
		want *tensor.Tensor[float32]
	}{
		{
			// all
			v: tensor.New([]int{2, 2}, []float32{
				1, 2,
				3, 4,
			}),
			axes: []int{0, 1},
			want: tensor.New(nil, []float32{
				1,
			}),
		},
		{
			// axis 0
			v: tensor.New([]int{2, 2}, []float32{
				2, 1,
				3, 4,
			}),
			axes: []int{0},
			want: tensor.New([]int{2}, []float32{
				2, 1,
			}),
		},
		{
			// axis 1
			v: tensor.New([]int{2, 2}, []float32{
				2, 1,
				3, 4,
			}),
			axes: []int{1},
			want: tensor.New([]int{2}, []float32{
				1,
				3,
			}),
		},
	}

	for _, c := range cases {
		got := tensor.Min(c.v, c.axes...)
		if !tensor.IsCloseAll(got, c.want) {
			t.Errorf("got=%v, want=%v", got.Data, c.want.Data)
		}
	}
}

func TestMean(t *testing.T) {
	cases := []struct {
		v    *tensor.Tensor[float32]
		axes []int
		want *tensor.Tensor[float32]
	}{
		{
			// scalar
			v:    tensor.New(nil, []float32{42}),
			axes: []int{0, 1},
			want: tensor.New(nil, []float32{42}),
		},
		{
			// all
			v: tensor.New([]int{2, 2}, []float32{
				1, 2,
				3, 4,
			}),
			axes: []int{0, 1},
			want: tensor.New(nil, []float32{
				2.5,
			}),
		},
		{
			// all
			v: tensor.New([]int{2, 2}, []float32{
				1, 2,
				3, 4,
			}),
			axes: []int{},
			want: tensor.New(nil, []float32{
				2.5,
			}),
		},
		{
			// axis 0
			v: tensor.New([]int{2, 2}, []float32{
				1, 2,
				3, 4,
			}),
			axes: []int{0},
			want: tensor.New([]int{2}, []float32{
				2, 3,
			}),
		},
		{
			// axis 1
			v: tensor.New([]int{2, 2}, []float32{
				1, 2,
				3, 4,
			}),
			axes: []int{1},
			want: tensor.New([]int{2}, []float32{
				1.5,
				3.5,
			}),
		},
		{
			// axis -1
			v: tensor.New([]int{2, 2}, []float32{
				1, 2,
				3, 4,
			}),
			axes: []int{-1},
			want: tensor.New([]int{2}, []float32{
				1.5,
				3.5,
			}),
		},
	}

	for _, c := range cases {
		got := tensor.Mean(c.v, c.axes...)
		if !tensor.IsCloseAll(got, c.want) {
			t.Errorf("got=%v, want=%v", got.Data, c.want.Data)
		}
	}
}

func TestVariance(t *testing.T) {
	cases := []struct {
		v    *tensor.Tensor[float32]
		axes []int
		want *tensor.Tensor[float32]
	}{
		{
			// scalar
			v:    tensor.New(nil, []float32{42}),
			axes: []int{0, 1},
			want: tensor.New(nil, []float32{0}),
		},
		{
			// all
			v: tensor.New([]int{2, 2}, []float32{
				1, 2,
				3, 4,
			}),
			axes: []int{0, 1},
			want: tensor.New(nil, []float32{
				1.25,
			}),
		},
		{
			// all
			v: tensor.New([]int{2, 2}, []float32{
				1, 2,
				3, 4,
			}),
			axes: []int{},
			want: tensor.New(nil, []float32{
				1.25,
			}),
		},
		{
			// axis 0
			v: tensor.New([]int{2, 2}, []float32{
				1, 2,
				3, 4,
			}),
			axes: []int{0},
			want: tensor.New([]int{2}, []float32{
				1, 1,
			}),
		},
		{
			// axis 1
			v: tensor.New([]int{2, 2}, []float32{
				1, 2,
				3, 4,
			}),
			axes: []int{1},
			want: tensor.New([]int{2}, []float32{
				0.25,
				0.25,
			}),
		},
		{
			// axis -1
			v: tensor.New([]int{2, 2}, []float32{
				1, 2,
				3, 4,
			}),
			axes: []int{-1},
			want: tensor.New([]int{2}, []float32{
				0.25,
				0.25,
			}),
		},
		{
			v: tensor.New([]int{2, 2, 2}, []float32{
				1, 2,
				3, 4,

				5, 6,
				7, 8,
			}),
			axes: []int{1, 2},
			want: tensor.New([]int{2}, []float32{
				1.25,
				1.25,
			}),
		},
		{
			v: tensor.New([]int{2, 2, 2}, []float32{
				1, 2,
				3, 4,

				5, 6,
				7, 8,
			}),
			axes: []int{0, 1, 2},
			want: tensor.New(nil, []float32{5.25}),
		},
		{
			v: tensor.New([]int{2, 3}, []float32{
				1, 2, 3,
				4, 5, 6,
			}),
			axes: []int{1},
			want: tensor.New([]int{2}, []float32{
				0.6666666667,
				0.6666666667,
			}),
		},
		{
			// 1 row, axis 0, should be all 0
			v: tensor.New([]int{1, 3}, []float32{
				10, 20, 30,
			}),
			axes: []int{0},
			want: tensor.New([]int{3}, []float32{
				0, 0, 0,
			}),
		},
		{
			v: tensor.New([]int{2, 2, 2}, []float32{
				1, 2,
				3, 4,

				5, 6,
				7, 8,
			}),
			axes: []int{1, -1}, // same as (1, 2)
			want: tensor.New([]int{2}, []float32{
				1.25,
				1.25,
			}),
		},
		{
			// 1 dim
			v: tensor.New([]int{5}, []float32{
				1, 2, 3, 4, 5,
			}),
			axes: []int{0},
			want: tensor.New(nil, []float32{
				2.0,
			}),
		},
	}

	for _, c := range cases {
		got := tensor.Variance(c.v, c.axes...)
		if !tensor.IsCloseAll(got, c.want) {
			t.Errorf("got=%v, want=%v", got.Data, c.want.Data)
		}
	}
}

func TestStdDev(t *testing.T) {
	cases := []struct {
		v    *tensor.Tensor[float32]
		axes []int
		want *tensor.Tensor[float32]
	}{
		{
			// scalar
			v:    tensor.New(nil, []float32{42}),
			axes: []int{0, 1},
			want: tensor.New(nil, []float32{0}),
		},
		{
			// all
			v: tensor.New([]int{2, 2}, []float32{
				1, 2,
				3, 4,
			}),
			axes: []int{0, 1},
			want: tensor.New(nil, []float32{
				math.Sqrt(1.25),
			}),
		},
		{
			// axis 0
			v: tensor.New([]int{2, 2}, []float32{
				1, 2,
				3, 4,
			}),
			axes: []int{0},
			want: tensor.New([]int{2}, []float32{
				1, 1,
			}),
		},
		{
			// axis 1
			v: tensor.New([]int{2, 2}, []float32{
				1, 2,
				3, 4,
			}),
			axes: []int{1},
			want: tensor.New([]int{2}, []float32{
				math.Sqrt(0.25),
				math.Sqrt(0.25),
			}),
		},
		{
			// axis -1
			v: tensor.New([]int{2, 2}, []float32{
				1, 2,
				3, 4,
			}),
			axes: []int{-1},
			want: tensor.New([]int{2}, []float32{
				math.Sqrt(0.25),
				math.Sqrt(0.25),
			}),
		},
		{
			v: tensor.New([]int{2, 2, 2}, []float32{
				1, 2,
				3, 4,

				5, 6,
				7, 8,
			}),
			axes: []int{1, 2},
			want: tensor.New([]int{2}, []float32{
				math.Sqrt(1.25),
				math.Sqrt(1.25),
			}),
		},
		{
			v: tensor.New([]int{2, 2, 2}, []float32{
				1, 2,
				3, 4,

				5, 6,
				7, 8,
			}),
			axes: []int{0, 1, 2},
			want: tensor.New(nil, []float32{
				math.Sqrt(5.25),
			}),
		},
	}

	for _, c := range cases {
		got := tensor.StdDev(c.v, c.axes...)
		if !tensor.IsCloseAll(got, c.want) {
			t.Errorf("got=%v, want=%v", got.Data, c.want.Data)
		}
	}
}

func TestTake(t *testing.T) {
	cases := []struct {
		v       *tensor.Tensor[int]
		indices []int
		axis    int
		want    *tensor.Tensor[int]
	}{
		{
			v: tensor.New([]int{3, 2}, []int{
				10, 11,
				20, 21,
				30, 31,
			}),
			axis:    0,
			indices: []int{0, 2},
			want: tensor.New([]int{2, 2}, []int{
				10, 11,
				30, 31,
			}),
		},
		{
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axis:    1,
			indices: []int{2, 0},
			want: tensor.New([]int{2, 2}, []int{
				3, 1,
				6, 4,
			}),
		},
		{
			v: tensor.New([]int{2, 2, 3},
				[]int{
					1, 2, 3,
					4, 5, 6,

					10, 11, 12,
					13, 14, 15,
				}),
			axis:    2,
			indices: []int{0, 2},
			want: tensor.New([]int{2, 2, 2}, []int{
				1, 3,
				4, 6,

				10, 12,
				13, 15,
			}),
		},
		{
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axis:    1,
			indices: []int{1, 1, 2},
			want: tensor.New([]int{2, 3}, []int{
				2, 2, 3,
				5, 5, 6,
			}),
		},
		{
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axis:    -1,
			indices: []int{1},
			want: tensor.New([]int{2, 1}, []int{
				2, 5,
			}),
		},
		{
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axis:    1,
			indices: []int{-1, 0},
			want: tensor.New([]int{2, 2}, []int{
				3, 1,
				6, 4,
			}),
		},
	}

	for _, c := range cases {
		got := tensor.Take(c.v, c.axis, c.indices)
		if !tensor.EqualAll(got, c.want) {
			t.Errorf("got=%v, want=%v", got.Data, c.want.Data)
		}
	}
}

func TestScatterAdd(t *testing.T) {
	cases := []struct {
		v, w    *tensor.Tensor[int]
		indices []int
		axis    int
		want    *tensor.Tensor[int]
	}{
		{
			// axis 0
			v: tensor.New([]int{3, 2}, []int{
				10, 11,
				20, 21,
				30, 31,
			}),
			w: tensor.New([]int{2, 2}, []int{
				1, 1,
				2, 2,
			}),
			axis:    0,
			indices: []int{0, 2},
			want: tensor.New([]int{3, 2}, []int{
				11, 12,
				20, 21,
				32, 33,
			}),
		},
		{
			// axis 1
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			w: tensor.New([]int{2, 2}, []int{
				10, 20,
				30, 40,
			}),
			axis:    1,
			indices: []int{2, 0},
			want: tensor.New([]int{2, 3}, []int{
				21, 2, 13,
				44, 5, 36,
			}),
		},
		{
			// axis 2
			v: tensor.New([]int{2, 2, 3},
				[]int{
					1, 2, 3,
					4, 5, 6,

					10, 11, 12,
					13, 14, 15,
				}),
			w: tensor.New([]int{2, 2, 2}, []int{
				100, 200,
				300, 400,

				1000, 1100,
				1200, 1300,
			}),
			axis:    2,
			indices: []int{0, 2},
			want: tensor.New([]int{2, 2, 3}, []int{
				101, 2, 203,
				304, 5, 406,

				1010, 11, 1112,
				1213, 14, 1315,
			}),
		},
		{
			// axis -1
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			w: tensor.New([]int{2, 1}, []int{
				10, 20,
			}),
			axis:    -1,
			indices: []int{1},
			want: tensor.New([]int{2, 3}, []int{
				1, 12, 3,
				4, 25, 6,
			}),
		},
		{
			// indices -1, 0
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			w: tensor.New([]int{2, 2}, []int{
				10, 20,
				30, 40,
			}),
			axis:    1,
			indices: []int{-1, 0},
			want: tensor.New([]int{2, 3}, []int{
				21, 2, 13,
				44, 5, 36,
			}),
		},
		{
			// duplicate indices
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			w: tensor.New([]int{2, 3}, []int{
				10, 20, 30,
				40, 50, 60,
			}),
			axis:    1,
			indices: []int{1, 1, 2},
			want: tensor.New([]int{2, 3}, []int{
				1, 32, 33,
				4, 95, 66,
			}),
		},
		{
			v: tensor.New([]int{4, 3}, []int{
				0, 0, 0,
				0, 0, 0,
				0, 0, 0,
				0, 0, 0,
			}),
			w: tensor.New([]int{4, 3}, []int{
				1, 1, 1,
				2, 2, 2,
				3, 3, 3,
				4, 4, 4,
			}),
			axis:    0,
			indices: []int{0, 1, 0, 1},
			want: tensor.New([]int{4, 3}, []int{
				4, 4, 4,
				6, 6, 6,
				0, 0, 0,
				0, 0, 0,
			}),
		},
	}

	for _, c := range cases {
		got := tensor.ScatterAdd(c.v, c.w, c.axis, c.indices)
		if !tensor.EqualAll(got, c.want) {
			t.Errorf("got=%v, want=%v", got.Data, c.want.Data)
		}
	}
}

func TestTensor_Seq2(t *testing.T) {
	cases := []struct {
		v    *tensor.Tensor[int]
		want [][]int
	}{
		{
			// scalar
			v:    tensor.New(nil, []int{42}),
			want: [][]int{{42}},
		},
		{
			// batch
			v: tensor.New([]int{2, 3, 2}, []int{
				10, 11,
				20, 21,
				30, 31,

				40, 41,
				50, 51,
				60, 61,
			}),
			want: [][]int{
				{10, 11},
				{20, 21},
				{30, 31},
				{40, 41},
				{50, 51},
				{60, 61},
			},
		},
	}

	for _, c := range cases {
		got := make([][]int, len(c.want))
		for i, row := range c.v.Seq2() {
			got[i] = row
		}

		for i := range c.want {
			if !tensor.SliceEqual(got[i], c.want[i]) {
				t.Errorf("got=%v, want=%v", got, c.want)
			}
		}
	}
}

func TestEqual(t *testing.T) {
	cases := []struct {
		v, w *tensor.Tensor[int]
		want *tensor.Tensor[int]
	}{
		{
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			w: tensor.New([]int{2, 3}, []int{
				1, 2, 0,
				4, 0, 6,
			}),
			want: tensor.New([]int{2, 3}, []int{
				1, 1, 0,
				1, 0, 1,
			}),
		},
	}

	for _, c := range cases {
		got := tensor.Equal(c.v, c.w)
		if !tensor.EqualAll(got, c.want) {
			t.Errorf("got=%v, want=%v", got.Data, c.want.Data)
		}
	}
}

func TestIsClose(t *testing.T) {
	cases := []struct {
		v, w *tensor.Tensor[float32]
		want *tensor.Tensor[int]
	}{
		{
			v: tensor.New([]int{2, 3}, []float32{
				1, 2, 3,
				4, 5, 6,
			}),
			w: tensor.New([]int{2, 3}, []float32{
				1, 2, 3.0000001,
				4, 5.00001, 6.1,
			}),
			want: tensor.New([]int{2, 3}, []int{
				1, 1, 1,
				1, 1, 0,
			}),
		},
	}

	for _, c := range cases {
		got := tensor.IsClose(c.v, c.w)
		if !tensor.EqualAll(got, c.want) {
			t.Errorf("got=%v, want=%v", got.Data, c.want.Data)
		}
	}
}

func TestIsClose_specialValues(t *testing.T) {
	cases := []struct {
		name    string
		x, y    []float32
		tol     []float32
		want    []int
		wantAll bool
	}{
		{
			name:    "sameSign",
			x:       []float32{math.Inf(1), math.Inf(-1)},
			y:       []float32{math.Inf(1), math.Inf(-1)},
			want:    []int{1, 1},
			wantAll: true,
		},
		{
			name:    "oppositeSigns",
			x:       []float32{math.Inf(1), math.Inf(-1)},
			y:       []float32{math.Inf(-1), math.Inf(1)},
			want:    []int{0, 0},
			wantAll: false,
		},
		{
			name:    "finiteAndInfinite",
			x:       []float32{math.Inf(1), math.Inf(-1), 1, -1},
			y:       []float32{1, -1, math.Inf(1), math.Inf(-1)},
			want:    []int{0, 0, 0, 0},
			wantAll: false,
		},
		{
			name:    "zeroTolerance",
			x:       []float32{math.Inf(1), math.Inf(-1), 1},
			y:       []float32{math.Inf(1), math.Inf(-1), 1},
			tol:     []float32{0},
			want:    []int{1, 1, 1},
			wantAll: true,
		},
		{
			name:    "customTolerance",
			x:       []float32{math.Inf(1), math.Inf(-1), 1, 1},
			y:       []float32{math.Inf(1), 0, 1.01, 1.5},
			tol:     []float32{0.01, 0.01},
			want:    []int{1, 0, 1, 0},
			wantAll: false,
		},
		{
			name:    "nan",
			x:       []float32{math.NaN(), math.NaN(), math.Inf(-1), 1},
			y:       []float32{math.NaN(), math.Inf(1), math.NaN(), math.NaN()},
			want:    []int{0, 0, 0, 0},
			wantAll: false,
		},
	}

	for _, c := range cases {
		x := tensor.New([]int{len(c.x)}, c.x)
		y := tensor.New([]int{len(c.y)}, c.y)

		if got := tensor.IsClose(x, y, c.tol...); !slices.Equal(got.Data, c.want) {
			t.Errorf("%s: IsClose = %v, want %v", c.name, got.Data, c.want)
		}

		if got := tensor.IsCloseAll(x, y, c.tol...); got != c.wantAll {
			t.Errorf("%s: IsCloseAll = %v, want %v", c.name, got, c.wantAll)
		}
	}
}

func TestEqualAll(t *testing.T) {
	cases := []struct {
		v, w *tensor.Tensor[int]
		want bool
	}{
		{
			v:    tensor.New([]int{2, 3}, []int{1, 2, 3, 4, 5, 6}),
			w:    tensor.New([]int{2, 3}, []int{1, 2, 3, 4, 5, 6}),
			want: true,
		},
		{
			v:    tensor.New([]int{2, 3}, []int{1, 2, 3, 4, 5, 6}),
			w:    tensor.New([]int{2, 3}, []int{6, 5, 4, 3, 2, 1}),
			want: false,
		},
		{
			v:    tensor.New([]int{2, 3}, []int{1, 2, 3, 4, 5, 6}),
			w:    tensor.New([]int{3, 2}, []int{1, 2, 3, 4, 5, 6}),
			want: false,
		},
	}

	for _, c := range cases {
		got := tensor.EqualAll(c.v, c.w)
		if got != c.want {
			t.Errorf("got=%v, want=%v", got, c.want)
		}
	}
}

func TestIsCloseAll(t *testing.T) {
	cases := []struct {
		v, w *tensor.Tensor[float32]
		want bool
	}{
		{
			v:    tensor.New([]int{2, 3}, []float32{1, 2, 3, 4, 5, 6}),
			w:    tensor.New([]int{2, 3}, []float32{1, 2, 3, 4, 5, 6}),
			want: true,
		},
		{
			v:    tensor.New([]int{2, 3}, []float32{1, 2, 3, 4, 5, 6}),
			w:    tensor.New([]int{2, 3}, []float32{1, 2, 3, 4, 5, 6.0000001}),
			want: true,
		},
		{
			v:    tensor.New([]int{2, 3}, []float32{1, 2, 3, 4, 5, 6}),
			w:    tensor.New([]int{2, 3}, []float32{1, 2, 3, 4, 5, 6.1}),
			want: false,
		},
		{
			v:    tensor.New([]int{2, 3}, []float32{1, 2, 3, 4, 5, 6}),
			w:    tensor.New([]int{3, 2}, []float32{1, 2, 3, 4, 5, 6}),
			want: false,
		},
	}

	for _, c := range cases {
		got := tensor.IsCloseAll(c.v, c.w)
		if got != c.want {
			t.Errorf("got=%v, want=%v", got, c.want)
		}
	}
}

func TestArgmax(t *testing.T) {
	cases := []struct {
		in   *tensor.Tensor[int]
		axis int
		out  *tensor.Tensor[int]
	}{
		{
			// scalar
			in: tensor.New([]int{5}, []int{
				1, 7, 3, 7, 2,
			}),
			axis: 0,
			out:  tensor.New(nil, []int{1}),
		},
		{
			// axis 0
			in: tensor.New([]int{2, 4}, []int{
				1, 2, 3, 4,
				4, 3, 2, 1,
			}),
			axis: 0,
			out: tensor.New([]int{4}, []int{
				1, 1, 0, 0,
			}),
		},
		{
			// axis 1
			in: tensor.New([]int{2, 4}, []int{
				1, 2, 3, 4,
				4, 3, 2, 1,
			}),
			axis: 1,
			out: tensor.New([]int{2}, []int{
				3,
				0,
			}),
		},
		{
			in: tensor.New([]int{2, 2, 3}, []int{
				1, 5, 2,
				9, 3, 0,

				4, 6, 7,
				1, 2, 8,
			}),
			axis: 2,
			out:  tensor.New([]int{2, 2}, []int{1, 0, 2, 2}),
		},
		{
			in: tensor.New([]int{3}, []int{
				5, 5, 5,
			}),
			axis: 0,
			out:  tensor.New([]int{}, []int{0}),
		},
		{
			in: tensor.New([]int{4}, []int{
				-10, -5, -20, -5,
			}),
			axis: 0,
			out:  tensor.New([]int{}, []int{1}),
		},
		{
			in: tensor.New([]int{2, 4}, []int{
				1, 2, 3, 4,
				4, 3, 2, 1,
			}),
			axis: -1,
			out:  tensor.New([]int{2}, []int{3, 0}),
		},
	}

	for _, c := range cases {
		got := tensor.Argmax(c.in, c.axis)
		if !tensor.EqualAll(got, c.out) {
			t.Errorf("axis=%d, got=%v(%v), want=%v(%v)", c.axis, got.Data, got.Shape, c.out.Data, c.out.Shape)
		}
	}
}

func TestArgmax_axisOrder(t *testing.T) {
	v := tensor.New([]int{2, 3, 4}, []int{
		1, 9, 3, 8,
		8, 2, 7, 6,
		4, 5, 1, 9,

		4, 5, 6, 1,
		1, 9, 0, 7,
		4, 1, 8, 2,
	})

	cases := []struct {
		name string
		in   *tensor.Tensor[int]
		axis int
		want *tensor.Tensor[int]
	}{
		{
			name: "three dimensional first axis",
			in:   v,
			axis: 0,
			want: tensor.New([]int{3, 4}, []int{1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0}),
		},
		{
			name: "three dimensional middle axis",
			in:   v,
			axis: 1,
			want: tensor.New([]int{2, 4}, []int{1, 0, 1, 2, 0, 1, 2, 1}),
		},
		{
			name: "three dimensional last axis",
			in:   v,
			axis: 2,
			want: tensor.New([]int{2, 3}, []int{1, 0, 3, 2, 1, 2}),
		},
		{
			name: "four dimensional middle axis",
			in:   tensor.Reshape(v, 2, 2, 3, 2),
			axis: 1,
			want: tensor.New([]int{2, 3, 2}, []int{1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0}),
		},
		{
			name: "equal sized remaining axes",
			in:   tensor.New([]int{2, 2, 2}, []int{0, 4, 0, 5, 3, 1, 2, 6}),
			axis: 0,
			want: tensor.New([]int{2, 2}, []int{1, 0, 1, 1}),
		},
		{
			name: "noncontiguous view",
			in:   tensor.Transpose(v, 2, 0, 1),
			axis: 0,
			want: tensor.New([]int{2, 3}, []int{1, 0, 3, 2, 1, 2}),
		},
		{
			name: "broadcast view keeps first index on ties",
			in:   tensor.BroadcastTo(tensor.New([]int{1, 2, 3}, []int{1, 3, 2, 4, 0, 5}), 2, 2, 3),
			axis: 0,
			want: tensor.Zeros[int](2, 3),
		},
		{
			name: "vector keeps first index on ties",
			in:   tensor.New([]int{5}, []int{1, 7, 3, 7, 2}),
			axis: 0,
			want: tensor.Scalar(1),
		},
	}

	for _, c := range cases {
		for _, axis := range []int{c.axis, c.axis - c.in.NumDims()} {
			got := tensor.Argmax(c.in, axis)
			if !tensor.SliceEqual(got.Shape, c.want.Shape) || !tensor.EqualAll(got, c.want) {
				t.Errorf("%s, axis %d: got %v(%v), want %v(%v)", c.name, axis, got.Data, got.Shape, c.want.Data, c.want.Shape)
			}

			gotFloat := tensor.Argmax(tensor.Float32(c.in), axis)
			if !tensor.SliceEqual(gotFloat.Shape, c.want.Shape) || !tensor.EqualAll(gotFloat, c.want) {
				t.Errorf("%s, axis %d (float32): got %v(%v), want %v(%v)", c.name, axis, gotFloat.Data, gotFloat.Shape, c.want.Data, c.want.Shape)
			}
		}
	}
}

func TestMatMul(t *testing.T) {
	cases := []struct {
		x, y *tensor.Tensor[float32]
		out  *tensor.Tensor[float32]
	}{
		{
			// batch
			x: tensor.New([]int{2, 2, 2, 3}, []float32{
				1, 2, 3,
				4, 5, 6,

				7, 8, 9,
				10, 11, 12,

				2, 1, 0,
				0, 1, 2,

				3, 3, 3,
				1, 2, 3,
			}),
			y: tensor.New([]int{2, 2, 3, 2}, []float32{
				1, 0,
				0, 1,
				1, 1,

				2, 2,
				3, 3,
				4, 4,

				1, 2,
				3, 4,
				5, 6,

				0, 1,
				1, 0,
				1, 1,
			}),
			out: tensor.New([]int{2, 2, 2, 2}, []float32{
				4, 5,
				10, 11,

				74, 74,
				101, 101,

				5, 8,
				13, 16,

				6, 6,
				5, 4,
			}),
		},
		{
			x: tensor.New([]int{2, 3}, []float32{
				1, 2, 3,
				4, 5, 6,
			}),
			y: tensor.New([]int{3, 2}, []float32{
				0, 0,
				0, 0,
				0, 0,
			}),
			out: tensor.New([]int{2, 2}, []float32{
				0, 0,
				0, 0,
			}),
		},
		{
			x: tensor.New([]int{1, 4}, []float32{
				1, 2, 3, 4,
			}),
			y: tensor.New([]int{4, 1}, []float32{
				1,
				2,
				3,
				4,
			}),
			out: tensor.New([]int{1, 1}, []float32{
				30,
			}),
		},
		{
			// broadcast
			x: tensor.New([]int{1, 2, 2}, []float32{
				1, 2,
				3, 4,
			}),
			y: tensor.New([]int{2, 2, 2}, []float32{
				1, 2,
				3, 4,

				1, 2,
				3, 4,
			}),
			out: tensor.New([]int{2, 2, 2}, []float32{
				7, 10,
				15, 22,

				7, 10,
				15, 22,
			}),
		},
		{
			// broadcast
			x: tensor.New([]int{2, 2}, []float32{
				1, 2,
				3, 4,
			}),
			y: tensor.New([]int{2, 2, 2}, []float32{
				1, 2,
				3, 4,

				1, 2,
				3, 4,
			}),
			out: tensor.New([]int{2, 2, 2}, []float32{
				7, 10,
				15, 22,

				7, 10,
				15, 22,
			}),
		},
		{
			// broadcast
			x: tensor.New([]int{2, 2, 2}, []float32{
				1, 2,
				3, 4,

				1, 2,
				3, 4,
			}),
			y: tensor.New([]int{2, 2}, []float32{
				1, 2,
				3, 4,
			}),

			out: tensor.New([]int{2, 2, 2}, []float32{
				7, 10,
				15, 22,

				7, 10,
				15, 22,
			}),
		},
	}

	for _, c := range cases {
		got := tensor.MatMul(c.x, c.y)
		if !tensor.IsCloseAll(got, c.out) {
			t.Errorf("got=%v(%v), want=%v(%v)", got.Data, got.Shape, c.out.Data, c.out.Shape)
		}
	}
}

func TestTranspose(t *testing.T) {
	cases := []struct {
		v    *tensor.Tensor[int]
		axes []int
		want *tensor.Tensor[int]
		cont *tensor.Tensor[int]
	}{
		{
			// scalar
			v:    tensor.New(nil, []int{42}),
			axes: nil,
			want: tensor.New(nil, []int{42}),
			cont: tensor.New(nil, []int{42}),
		},
		{
			// axes 0, 1
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axes: []int{0, 1},
			want: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			cont: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
		},
		{
			// axes 1, 0
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axes: []int{1, 0},
			want: &tensor.Tensor[int]{
				Shape:  []int{3, 2},
				Stride: []int{1, 3},
				Data: []int{
					1, 2, 3,
					4, 5, 6,
				},
			},
			cont: tensor.New([]int{3, 2}, []int{
				1, 4,
				2, 5,
				3, 6,
			}),
		},
		{
			// axes -1, -2
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axes: []int{-1, -2},
			want: &tensor.Tensor[int]{
				Shape:  []int{3, 2},
				Stride: []int{1, 3},
				Data: []int{
					1, 2, 3,
					4, 5, 6,
				},
			},
			cont: tensor.New([]int{3, 2}, []int{
				1, 4,
				2, 5,
				3, 6,
			}),
		},
	}

	for _, c := range cases {
		got := tensor.Transpose(c.v, c.axes...)
		if !tensor.EqualAll(got, c.want) {
			t.Errorf("axes=%v, got=%v, want=%v", c.axes, got.Data, c.want.Data)
		}

		if !tensor.EqualAll(tensor.Clone(got), c.cont) {
			t.Errorf("axes=%v, got=%v, cont=%v", c.axes, tensor.Clone(got).Data, c.cont.Data)
		}
	}
}

func TestFlip(t *testing.T) {
	cases := []struct {
		v    *tensor.Tensor[int]
		axes []int
		want *tensor.Tensor[int]
	}{
		{
			// scalar
			v:    tensor.New(nil, []int{42}),
			axes: nil,
			want: tensor.New(nil, []int{42}),
		},
		{
			// all
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axes: []int{0, 1},
			want: tensor.New([]int{2, 3}, []int{
				6, 5, 4,
				3, 2, 1,
			}),
		},
		{
			// all
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axes: []int{},
			want: tensor.New([]int{2, 3}, []int{
				6, 5, 4,
				3, 2, 1,
			}),
		},
		{
			// axis 0
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axes: []int{0},
			want: tensor.New([]int{2, 3}, []int{
				4, 5, 6,
				1, 2, 3,
			}),
		},
		{
			// axis 1
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axes: []int{1},
			want: tensor.New([]int{2, 3}, []int{
				3, 2, 1,
				6, 5, 4,
			}),
		},
	}

	for _, c := range cases {
		got := tensor.Flip(c.v, c.axes...)
		if !tensor.EqualAll(got, c.want) {
			t.Errorf("axes=%v, got=%v, want=%v", c.axes, got.Data, c.want.Data)
		}
	}
}

func TestSqueeze(t *testing.T) {
	cases := []struct {
		v    *tensor.Tensor[int]
		axes []int
		want *tensor.Tensor[int]
		cont *tensor.Tensor[int]
	}{
		{
			v: tensor.New([]int{1, 2, 1, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axes: []int{},
			want: &tensor.Tensor[int]{
				Shape:  []int{2, 3},
				Stride: []int{3, 1},
				Data: []int{
					1, 2, 3,
					4, 5, 6,
				},
			},
			cont: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
		},
		{
			// axis 0
			v: tensor.New([]int{1, 2, 1, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axes: []int{0},
			want: &tensor.Tensor[int]{
				Shape:  []int{2, 1, 3},
				Stride: []int{3, 3, 1},
				Data: []int{
					1, 2, 3,
					4, 5, 6,
				},
			},
			cont: tensor.New([]int{2, 1, 3}, []int{
				1, 2, 3,

				4, 5, 6,
			}),
		},
		{
			// axis 2
			v: tensor.New([]int{1, 2, 1, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axes: []int{2},
			want: &tensor.Tensor[int]{
				Shape:  []int{1, 2, 3},
				Stride: []int{6, 3, 1},
				Data: []int{
					1, 2, 3,
					4, 5, 6,
				},
			},
			cont: tensor.New([]int{1, 2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
		},
		{
			// axis -2
			v: tensor.New([]int{1, 2, 1, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axes: []int{-2},
			want: &tensor.Tensor[int]{
				Shape:  []int{1, 2, 3},
				Stride: []int{6, 3, 1},
				Data: []int{
					1, 2, 3,
					4, 5, 6,
				},
			},
			cont: tensor.New([]int{1, 2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
		},
		{
			// axis -4
			v: tensor.New([]int{1, 2, 1, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axes: []int{-4},
			want: &tensor.Tensor[int]{
				Shape:  []int{2, 1, 3},
				Stride: []int{3, 3, 1},
				Data: []int{
					1, 2, 3,
					4, 5, 6,
				},
			},
			cont: tensor.New([]int{2, 1, 3}, []int{
				1, 2, 3,

				4, 5, 6,
			}),
		},
	}

	for _, c := range cases {
		got := tensor.Squeeze(c.v, c.axes...)
		if !tensor.EqualAll(got, c.want) {
			t.Errorf("axes=%v, got=%v, want=%v", c.axes, got.Data, c.want.Data)
		}

		if !tensor.EqualAll(tensor.Clone(got), c.cont) {
			t.Errorf("axes=%v, got=%v, cont=%v", c.axes, tensor.Clone(got).Data, c.cont.Data)
		}
	}
}

func TestUnsqueeze(t *testing.T) {
	cases := []struct {
		v    *tensor.Tensor[int]
		axis int
		want *tensor.Tensor[int]
	}{
		{
			// axis 0
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axis: 0,
			want: tensor.New([]int{1, 2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
		},
		{
			// axis 1
			v: tensor.New([]int{2, 1, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axis: 1,
			want: tensor.New([]int{2, 1, 1, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
		},
		{
			// axis 3
			v: tensor.New([]int{2, 1, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axis: 3,
			want: tensor.New([]int{2, 1, 3, 1}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
		},
		{
			// axis -1
			v: tensor.New([]int{2, 1, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axis: -1,
			want: tensor.New([]int{2, 1, 3, 1}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
		},
		{
			// axis -2
			v: tensor.New([]int{2, 1, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axis: -2,
			want: tensor.New([]int{2, 1, 1, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
		},
	}

	for _, c := range cases {
		got := tensor.Unsqueeze(c.v, c.axis)
		if !tensor.EqualAll(got, c.want) {
			t.Errorf("axis=%v, got=%v, want=%v", c.axis, got.Data, c.want.Data)
		}
	}
}

func TestBroadcastTo(t *testing.T) {
	cases := []struct {
		v     *tensor.Tensor[int]
		shape []int
		want  *tensor.Tensor[int]
		cont  *tensor.Tensor[int]
	}{
		{
			// scalar
			v:     tensor.New(nil, []int{42}),
			shape: []int{2, 2},
			want: &tensor.Tensor[int]{
				Shape:  []int{2, 2},
				Stride: []int{0, 0},
				Data:   []int{42},
			},
			cont: tensor.New([]int{2, 2}, []int{
				42, 42,
				42, 42,
			}),
		},
		{
			// axis 0
			v: tensor.New([]int{1, 4}, []int{
				1, 2, 3, 4,
			}),
			shape: []int{2, 4},
			want: &tensor.Tensor[int]{
				Shape:  []int{2, 4},
				Stride: []int{0, 1},
				Data:   []int{1, 2, 3, 4},
			},
			cont: tensor.New([]int{2, 4}, []int{
				1, 2, 3, 4,
				1, 2, 3, 4,
			}),
		},
		{
			// axis 1
			v: tensor.New([]int{4, 1}, []int{
				1,
				2,
				3,
				4,
			}),
			shape: []int{4, 2},
			want: &tensor.Tensor[int]{
				Shape:  []int{4, 2},
				Stride: []int{1, 0},
				Data: []int{
					1,
					2,
					3,
					4,
				},
			},
			cont: tensor.New([]int{4, 2}, []int{
				1, 1,
				2, 2,
				3, 3,
				4, 4,
			}),
		},
		{
			// same
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			shape: []int{2, 3},
			want: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			cont: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
		},
		{
			// shape 2, 2, 4
			v: tensor.New([]int{1, 4}, []int{
				1, 2, 3, 4,
			}),
			shape: []int{2, 2, 4},
			want: &tensor.Tensor[int]{
				Shape:  []int{2, 2, 4},
				Stride: []int{0, 0, 1},
				Data:   []int{1, 2, 3, 4},
			},
			cont: tensor.New([]int{2, 2, 4}, []int{
				1, 2, 3, 4,
				1, 2, 3, 4,

				1, 2, 3, 4,
				1, 2, 3, 4,
			}),
		},
		{
			// shape 3, 2, 4
			v: tensor.New([]int{1, 2, 1}, []int{
				1,
				2,
			}),
			shape: []int{3, 2, 4},
			want: &tensor.Tensor[int]{
				Shape:  []int{3, 2, 4},
				Stride: []int{0, 1, 0},
				Data:   []int{1, 2},
			},
			cont: tensor.New([]int{3, 2, 4}, []int{
				1, 1, 1, 1,
				2, 2, 2, 2,

				1, 1, 1, 1,
				2, 2, 2, 2,

				1, 1, 1, 1,
				2, 2, 2, 2,
			}),
		},
	}

	for _, c := range cases {
		got := tensor.BroadcastTo(c.v, c.shape...)
		if !tensor.EqualAll(got, c.want) {
			t.Errorf("shape=%v, got=%v, want=%v", c.shape, got.Stride, c.want)
		}

		if !tensor.EqualAll(tensor.Clone(got), c.cont) {
			t.Errorf("shape=%v, got=%v, cont=%v", c.shape, tensor.Clone(got).Data, c.cont.Data)
		}
	}
}

func TestBroadcastTo_writable(t *testing.T) {
	cases := []struct {
		name    string
		shape   []int
		indices []int
	}{
		{
			name:    "same shape",
			shape:   []int{2, 3},
			indices: []int{0, 0},
		},
		{
			name:    "prepend size 1 axis",
			shape:   []int{1, 2, 3},
			indices: []int{0, 0, 0},
		},
	}

	for _, c := range cases {
		v := tensor.New([]int{2, 3}, []int{
			1, 2, 3,
			4, 5, 6,
		})

		w := tensor.BroadcastTo(v, c.shape...)
		if w.ReadOnly {
			t.Fatalf("%s: broadcast should preserve writability", c.name)
		}

		w.Set(c.indices, 9)
		if v.At(0, 0) != 9 {
			t.Fatalf("%s: got=%v, want=%v", c.name, v.At(0, 0), 9)
		}

		if &v.Data[0] != &w.Data[0] {
			t.Fatalf("%s: broadcast should remain a view", c.name)
		}
	}
}

func TestSumTo(t *testing.T) {
	cases := []struct {
		v     *tensor.Tensor[int]
		shape []int
		want  *tensor.Tensor[int]
	}{
		{
			// scalar
			v:     tensor.New(nil, []int{42}),
			shape: []int{},
			want:  tensor.New(nil, []int{42}),
		},
		{
			// same
			v:     tensor.New([]int{2, 3}, []int{1, 2, 3, 4, 5, 6}),
			shape: []int{2, 3},
			want:  tensor.New([]int{2, 3}, []int{1, 2, 3, 4, 5, 6}),
		},
		{
			// all
			v:     tensor.New([]int{2, 3}, []int{1, 2, 3, 4, 5, 6}),
			shape: []int{},
			want:  tensor.New(nil, []int{21}),
		},
		{
			// shape 1, 4
			v: tensor.New([]int{2, 4}, []int{
				1, 2, 3, 4,
				5, 6, 7, 8,
			}),
			shape: []int{4},
			want:  tensor.New([]int{4}, []int{6, 8, 10, 12}),
		},
		{
			// shape 4, 1
			v: tensor.New([]int{4, 2}, []int{
				1, 2,
				3, 4,
				5, 6,
				7, 8,
			}),
			shape: []int{4, 1},
			want:  tensor.New([]int{4, 1}, []int{3, 7, 11, 15}),
		},
		{
			// shape 1, 2, 4
			v: tensor.New([]int{2, 2, 4}, []int{
				1, 2, 3, 4,
				5, 6, 7, 8,

				9, 10, 11, 12,
				13, 14, 15, 16,
			}),
			shape: []int{1, 2, 4},
			want: tensor.New([]int{1, 2, 4}, []int{
				10, 12, 14, 16,
				18, 20, 22, 24,
			}),
		},
		{
			// shape 3, 1, 4
			v: tensor.New([]int{3, 2, 4}, []int{
				1, 2, 3, 4,
				5, 6, 7, 8,

				9, 10, 11, 12,
				13, 14, 15, 16,

				17, 18, 19, 20,
				21, 22, 23, 24,
			}),
			shape: []int{3, 1, 4},
			want: tensor.New([]int{3, 1, 4}, []int{
				6, 8, 10, 12,
				22, 24, 26, 28,
				38, 40, 42, 44,
			}),
		},
	}

	for _, c := range cases {
		got := tensor.SumTo(c.v, c.shape...)
		if !tensor.EqualAll(got, c.want) {
			t.Errorf("shape=%v, got=%v, want=%v", c.shape, got.Data, c.want.Data)
		}
	}
}

func TestConcat(t *testing.T) {
	cases := []struct {
		x    []*tensor.Tensor[int]
		axis int
		want *tensor.Tensor[int]
	}{
		{
			// axis 0
			x: []*tensor.Tensor[int]{
				tensor.New([]int{2, 3}, []int{
					1, 2, 3,
					4, 5, 6,
				}),
				tensor.New([]int{1, 3}, []int{
					7, 8, 9,
				}),
			},
			axis: 0,
			want: tensor.New([]int{3, 3}, []int{
				1, 2, 3,
				4, 5, 6,
				7, 8, 9,
			}),
		},
		{
			// axis 1
			x: []*tensor.Tensor[int]{
				tensor.New([]int{2, 2}, []int{
					1, 2,
					3, 4,
				}),
				tensor.New([]int{2, 3}, []int{
					5, 6, 7,
					8, 9, 10,
				}),
			},
			axis: 1,
			want: tensor.New([]int{2, 5}, []int{
				1, 2, 5, 6, 7,
				3, 4, 8, 9, 10,
			}),
		},
		{
			// axis -1
			x: []*tensor.Tensor[int]{
				tensor.New([]int{2, 2}, []int{
					1, 2,
					3, 4,
				}),
				tensor.New([]int{2, 3}, []int{
					5, 6, 7,
					8, 9, 10,
				}),
			},
			axis: -1,
			want: tensor.New([]int{2, 5}, []int{
				1, 2, 5, 6, 7,
				3, 4, 8, 9, 10,
			}),
		},
		{
			// batch
			x: []*tensor.Tensor[int]{
				tensor.New([]int{1, 2, 2}, []int{
					1, 2,
					3, 4,
				}),
				tensor.New([]int{1, 2, 2}, []int{
					5, 6,
					7, 8,
				}),
			},
			axis: 0,
			want: tensor.New([]int{2, 2, 2}, []int{
				1, 2,
				3, 4,

				5, 6,
				7, 8,
			}),
		},
	}

	for _, c := range cases {
		got := tensor.Concat(c.x, c.axis)
		if !tensor.EqualAll(got, c.want) {
			t.Errorf("axis=%v, got=%v, want=%v", c.axis, got.Data, c.want.Data)
		}
	}
}

func TestStack(t *testing.T) {
	cases := []struct {
		x    []*tensor.Tensor[int]
		axis int
		want *tensor.Tensor[int]
	}{
		{
			// axis 0
			x: []*tensor.Tensor[int]{
				tensor.New([]int{2, 3}, []int{
					1, 2, 3,
					4, 5, 6,
				}),
				tensor.New([]int{2, 3}, []int{
					7, 8, 9,
					10, 11, 12,
				}),
			},
			axis: 0,
			want: tensor.New([]int{2, 2, 3}, []int{
				1, 2, 3,
				4, 5, 6,

				7, 8, 9,
				10, 11, 12,
			}),
		},
		{
			// axis 1
			x: []*tensor.Tensor[int]{
				tensor.New([]int{2, 3}, []int{
					1, 2, 3,
					4, 5, 6,
				}),
				tensor.New([]int{2, 3}, []int{
					7, 8, 9,
					10, 11, 12,
				}),
			},
			axis: 1,
			want: tensor.New([]int{2, 2, 3}, []int{
				1, 2, 3,
				7, 8, 9,

				4, 5, 6,
				10, 11, 12,
			}),
		},
		{
			// axis -1
			x: []*tensor.Tensor[int]{
				tensor.New([]int{2, 3}, []int{
					1, 2, 3,
					4, 5, 6,
				}),
				tensor.New([]int{2, 3}, []int{
					7, 8, 9,
					10, 11, 12,
				}),
			},
			axis: -1,
			want: tensor.New([]int{2, 3, 2}, []int{
				1, 7,
				2, 8,
				3, 9,

				4, 10,
				5, 11,
				6, 12,
			}),
		},
	}

	for _, c := range cases {
		got := tensor.Stack(c.x, c.axis)
		if !tensor.EqualAll(got, c.want) {
			t.Errorf("axis=%v, got=%v, want=%v", c.axis, got.Data, c.want.Data)
		}
	}
}

func TestSplit(t *testing.T) {
	cases := []struct {
		v    *tensor.Tensor[int]
		size []int
		axis int
		want []*tensor.Tensor[int]
	}{
		{
			// axis 0 even
			v: tensor.New([]int{4, 3}, []int{
				1, 2, 3,
				4, 5, 6,
				7, 8, 9,
				10, 11, 12,
			}),
			size: []int{2, 2},
			axis: 0,
			want: []*tensor.Tensor[int]{
				tensor.New([]int{2, 3}, []int{
					1, 2, 3,
					4, 5, 6,
				}),
				tensor.New([]int{2, 3}, []int{
					7, 8, 9,
					10, 11, 12,
				}),
			},
		},
		{
			// axis 0
			v: tensor.New([]int{4, 3}, []int{
				1, 2, 3,
				4, 5, 6,
				7, 8, 9,
				10, 11, 12,
			}),
			size: []int{1, 3},
			axis: 0,
			want: []*tensor.Tensor[int]{
				tensor.New([]int{1, 3}, []int{
					1, 2, 3,
				}),
				tensor.New([]int{3, 3}, []int{
					4, 5, 6,
					7, 8, 9,
					10, 11, 12,
				}),
			},
		},
		{
			// axis 1
			v: tensor.New([]int{2, 4}, []int{
				1, 2, 3, 4,
				5, 6, 7, 8,
			}),
			size: []int{2, 2},
			axis: 1,
			want: []*tensor.Tensor[int]{
				tensor.New([]int{2, 2}, []int{
					1, 2,
					5, 6,
				}),
				tensor.New([]int{2, 2}, []int{
					3, 4,
					7, 8,
				}),
			},
		},
		{
			// batch
			v: tensor.New([]int{2, 2, 3}, []int{
				1, 2, 3,
				4, 5, 6,

				7, 8, 9,
				10, 11, 12,
			}),
			size: []int{1, 1},
			axis: 0,
			want: []*tensor.Tensor[int]{
				tensor.New([]int{1, 2, 3}, []int{
					1, 2, 3,
					4, 5, 6,
				}),
				tensor.New([]int{1, 2, 3}, []int{
					7, 8, 9,
					10, 11, 12,
				}),
			},
		},
	}

	for _, c := range cases {
		got := tensor.Split(c.v, c.size, c.axis)
		if len(got) != len(c.want) {
			t.Errorf("size=%v, axis=%v, got len=%v, want len=%v", c.size, c.axis, len(got), len(c.want))
			continue
		}

		for i := range got {
			if !tensor.EqualAll(got[i], c.want[i]) {
				t.Errorf("size=%v, axis=%v, got=%v(%v), want=%v(%v)", c.size, c.axis, got[i].Data, got[i].Shape, c.want[i].Data, c.want[i].Shape)
			}
		}
	}
}

func TestTile(t *testing.T) {
	cases := []struct {
		v    *tensor.Tensor[int]
		n    int
		axis int
		want *tensor.Tensor[int]
	}{
		{
			// scalar
			v:    tensor.New(nil, []int{42}),
			n:    3,
			axis: 0,
			want: tensor.New([]int{3}, []int{42, 42, 42}),
		},
		{
			// axis 0
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			n:    2,
			axis: 0,
			want: tensor.New([]int{4, 3}, []int{
				1, 2, 3,
				4, 5, 6,
				1, 2, 3,
				4, 5, 6,
			}),
		},
		{
			// axis 1
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			n:    2,
			axis: 1,
			want: tensor.New([]int{2, 6}, []int{
				1, 2, 3, 1, 2, 3,
				4, 5, 6, 4, 5, 6,
			}),
		},
		{
			// batch
			v: tensor.New([]int{1, 2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			n:    2,
			axis: 0,
			want: tensor.New([]int{2, 2, 3}, []int{
				1, 2, 3,
				4, 5, 6,

				1, 2, 3,
				4, 5, 6,
			}),
		},
	}

	for _, c := range cases {
		got := tensor.Tile(c.v, c.n, c.axis)
		if !tensor.EqualAll(got, c.want) {
			t.Errorf("n=%v, axis=%v, got=%v, want=%v", c.n, c.axis, got.Data, c.want.Data)
		}
	}
}

func TestRepeat(t *testing.T) {
	cases := []struct {
		v    *tensor.Tensor[int]
		n    int
		axis int
		want *tensor.Tensor[int]
	}{
		{
			// scalar
			v:    tensor.New(nil, []int{42}),
			n:    3,
			axis: 0,
			want: tensor.New([]int{3}, []int{42, 42, 42}),
		},
		{
			// axis 0
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			n:    2,
			axis: 0,
			want: tensor.New([]int{4, 3}, []int{
				1, 2, 3,
				1, 2, 3,
				4, 5, 6,
				4, 5, 6,
			}),
		},
		{
			// axis 1
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			n:    2,
			axis: 1,
			want: tensor.New([]int{2, 6}, []int{
				1, 1, 2, 2, 3, 3,
				4, 4, 5, 5, 6, 6,
			}),
		},
	}

	for _, c := range cases {
		got := tensor.Repeat(c.v, c.n, c.axis)
		if !tensor.EqualAll(got, c.want) {
			t.Errorf("n=%v, axis=%v, got=%v, want=%v", c.n, c.axis, got.Data, c.want.Data)
		}
	}
}

func TestTril(t *testing.T) {
	cases := []struct {
		v    *tensor.Tensor[int]
		k    int
		want *tensor.Tensor[int]
	}{
		{
			// scalar
			v:    tensor.New(nil, []int{42}),
			k:    0,
			want: tensor.New(nil, []int{42}),
		},
		{
			// 1 dim
			v:    tensor.New([]int{3}, []int{1, 2, 3}),
			k:    0,
			want: tensor.New([]int{3}, []int{1, 2, 3}),
		},
		{
			// k 0
			v: tensor.New([]int{3, 3}, []int{
				1, 2, 3,
				4, 5, 6,
				7, 8, 9,
			}),
			k: 0,
			want: tensor.New([]int{3, 3}, []int{
				1, 0, 0,
				4, 5, 0,
				7, 8, 9,
			}),
		},
		{
			// k 1
			v: tensor.New([]int{3, 3}, []int{
				1, 2, 3,
				4, 5, 6,
				7, 8, 9,
			}),
			k: 1,
			want: tensor.New([]int{3, 3}, []int{
				1, 2, 0,
				4, 5, 6,
				7, 8, 9,
			}),
		},
		{
			// k -1
			v: tensor.New([]int{3, 3}, []int{
				1, 2, 3,
				4, 5, 6,
				7, 8, 9,
			}),
			k: -1,
			want: tensor.New([]int{3, 3}, []int{
				0, 0, 0,
				4, 0, 0,
				7, 8, 0,
			}),
		},
		{
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			k: 0,
			want: tensor.New([]int{2, 3}, []int{
				1, 0, 0,
				4, 5, 0,
			}),
		},
		{
			v: tensor.New([]int{3, 2}, []int{
				1, 2,
				3, 4,
				5, 6,
			}),
			k: 0,
			want: tensor.New([]int{3, 2}, []int{
				1, 0,
				3, 4,
				5, 6,
			}),
		},
		{
			// large k
			v: tensor.New([]int{2, 2}, []int{
				1, 2,
				3, 4,
			}),
			k: 5,
			want: tensor.New([]int{2, 2}, []int{
				1, 2,
				3, 4,
			}),
		},
		{
			// small k
			v: tensor.New([]int{2, 2}, []int{
				1, 2,
				3, 4,
			}),
			k: -5,
			want: tensor.New([]int{2, 2}, []int{
				0, 0,
				0, 0,
			}),
		},
		{
			// batch
			v: tensor.New([]int{2, 2, 2}, []int{
				1, 2,
				3, 4,

				5, 6,
				7, 8,
			}),
			k: 0,
			want: tensor.New([]int{2, 2, 2}, []int{
				1, 0,
				3, 4,

				5, 0,
				7, 8,
			}),
		},
	}

	for _, c := range cases {
		got := tensor.Tril(c.v, c.k)
		if !tensor.EqualAll(got, c.want) {
			t.Errorf("k=%v, got=%v, want=%v", c.k, got.Data, c.want.Data)
		}
	}
}

func TestFlatIndex(t *testing.T) {
	cases := []struct {
		v       *tensor.Tensor[int]
		indices []int
		want    int
	}{
		{v: tensor.Zeros[int](2, 3), indices: []int{0, 0}, want: 0},
		{v: tensor.Zeros[int](2, 3), indices: []int{0, 1}, want: 1},
		{v: tensor.Zeros[int](2, 3), indices: []int{0, 2}, want: 2},
		{v: tensor.Zeros[int](2, 3), indices: []int{1, 0}, want: 3},
		{v: tensor.Zeros[int](2, 3), indices: []int{1, 1}, want: 4},
		{v: tensor.Zeros[int](2, 3), indices: []int{1, 2}, want: 5},
	}

	for _, c := range cases {
		got := tensor.FlatIndex(c.v, c.indices...)
		if got != c.want {
			t.Errorf("indices=%v, got=%v, want=%v", c.indices, got, c.want)
		}
	}
}

func TestStride(t *testing.T) {
	cases := []struct {
		shape []int
		want  []int
	}{
		{shape: []int{}, want: nil},
		{shape: []int{5}, want: []int{1}},
		{shape: []int{2, 3}, want: []int{3, 1}},
		{shape: []int{2, 3, 4}, want: []int{12, 4, 1}},
		{shape: []int{4, 1, 2}, want: []int{2, 2, 1}},
	}

	for _, c := range cases {
		got := tensor.Stride(c.shape...)
		if !tensor.SliceEqual(got, c.want) {
			t.Errorf("shape=%v, got=%v, want=%v", c.shape, got, c.want)
		}
	}
}

func TestBroadcastShape(t *testing.T) {
	cases := []struct {
		s0       []int
		s1       []int
		keepLast int
		want0    []int
		want1    []int
		hasErr   bool
	}{
		{s0: []int{2, 3}, s1: []int{2, 3}, want0: []int{2, 3}, want1: []int{2, 3}},
		{s0: []int{2, 3}, s1: []int{1, 3}, want0: []int{2, 3}, want1: []int{2, 3}},
		{s0: []int{2, 3}, s1: []int{2, 1}, want0: []int{2, 3}, want1: []int{2, 3}},
		{s0: []int{2, 3}, s1: []int{1, 1}, want0: []int{2, 3}, want1: []int{2, 3}},
		{s0: []int{1, 3}, s1: []int{2, 3}, want0: []int{2, 3}, want1: []int{2, 3}},
		{s0: []int{2, 1}, s1: []int{2, 3}, want0: []int{2, 3}, want1: []int{2, 3}},
		{s0: []int{1, 1}, s1: []int{2, 3}, want0: []int{2, 3}, want1: []int{2, 3}},
		{s0: []int{1, 3, 5}, s1: []int{1, 3, 1}, want0: []int{1, 3, 5}, want1: []int{1, 3, 5}},
		{s0: []int{2, 1, 3}, s1: []int{1, 4, 1}, want0: []int{2, 4, 3}, want1: []int{2, 4, 3}},
		{s0: []int{8, 1, 6, 1}, s1: []int{7, 1, 5}, want0: []int{8, 7, 6, 5}, want1: []int{8, 7, 6, 5}},
		{s0: nil, s1: []int{2, 3}, want0: []int{2, 3}, want1: []int{2, 3}},
		{s0: []int{2, 3}, s1: nil, want0: []int{2, 3}, want1: []int{2, 3}},
		{s0: []int{}, s1: []int{2, 3}, want0: []int{2, 3}, want1: []int{2, 3}},
		{s0: []int{2, 3}, s1: []int{}, want0: []int{2, 3}, want1: []int{2, 3}},
		{s0: nil, s1: nil, want0: []int{}, want1: []int{}},
		{s0: []int{}, s1: []int{}, want0: []int{}, want1: []int{}},
		{s0: []int{3}, s1: []int{2, 3}, want0: []int{2, 3}, want1: []int{2, 3}},
		// keepLast=2
		{s0: []int{1, 1, 3}, s1: []int{2, 3, 1}, keepLast: 2, want0: []int{2, 1, 3}, want1: []int{2, 3, 1}},
		{s0: []int{4, 1, 3}, s1: []int{1, 3, 1}, keepLast: 2, want0: []int{4, 1, 3}, want1: []int{4, 3, 1}},
		{s0: []int{2, 3}, s1: []int{2, 3}, keepLast: 2, want0: []int{2, 3}, want1: []int{2, 3}},
		{s0: []int{1, 2, 1, 3}, s1: []int{2, 1, 3, 1}, keepLast: 2, want0: []int{2, 2, 1, 3}, want1: []int{2, 2, 3, 1}},
		// error
		{s0: []int{4, 5}, s1: []int{2, 3}, hasErr: true},
		{s0: []int{3}, s1: []int{2, 3, 4}, hasErr: true},
		{s0: []int{2, 3, 4}, s1: []int{2, 4, 4}, hasErr: true},
		{s0: []int{3, 4}, s1: []int{4, 3}, hasErr: true},
		{s0: []int{2, 3, 4}, s1: []int{3, 2, 4}, keepLast: 2, hasErr: true},
		{s0: []int{4, 1, 3, 4}, s1: []int{2, 3, 2, 4}, keepLast: 2, hasErr: true},
		{s0: []int{3, 3}, s1: []int{1, 1, 4, 1}, keepLast: 3, hasErr: true},
		{s0: []int{1, 1, 4, 1}, s1: []int{3, 3}, keepLast: 3, hasErr: true},
	}

	for _, c := range cases {
		got0, got1, err := tensor.BroadcastShape(c.s0, c.s1, c.keepLast)
		if err != nil {
			if c.hasErr {
				continue
			}

			t.Errorf("unexpected error for shapes %v and %v: %v", c.s0, c.s1, err)
		}

		if !tensor.SliceEqual(got0, c.want0) {
			t.Errorf("s0=%v, got0=%v, want0=%v", c.s0, got0, c.want0)
		}

		if !tensor.SliceEqual(got1, c.want1) {
			t.Errorf("s1=%v, got1=%v, want1=%v", c.s1, got1, c.want1)
		}
	}
}

func TestArrayEqual(t *testing.T) {
	cases := []struct {
		a, b []int
		want bool
	}{
		{
			a:    []int{2, 3},
			b:    []int{2, 3},
			want: true,
		},
		{
			a:    []int{2, 3},
			b:    []int{1, 3},
			want: false,
		},
		{
			a:    []int{2, 3},
			b:    []int{2},
			want: false,
		},
	}

	for _, c := range cases {
		got := tensor.SliceEqual(c.a, c.b)
		if got != c.want {
			t.Errorf("a=%v, b=%v, got=%v, want=%v", c.a, c.b, got, c.want)
		}
	}
}

func TestSet_invalid(t *testing.T) {
	cases := []struct {
		v       *tensor.Tensor[int]
		indices []int
		value   int
	}{
		{
			v: tensor.BroadcastTo(tensor.New(
				[]int{2, 2},
				[]int{
					1, 2,
					3, 4,
				},
			), 3, 2, 2),
			indices: []int{2, 1, 1},
			value:   42,
		},
	}

	for _, c := range cases {
		func() {
			defer func() {
				if r := recover(); r != nil {
					return
				}

				t.Errorf("unexpected panic for indices %v", c.indices)
			}()

			c.v.Set(c.indices, c.value)
			t.Fail()
		}()
	}
}

func TestAddAt_invalid(t *testing.T) {
	cases := []struct {
		v       *tensor.Tensor[int]
		indices []int
		value   int
	}{
		{
			v: tensor.BroadcastTo(tensor.New(
				[]int{2, 2},
				[]int{
					1, 2,
					3, 4,
				},
			), 3, 2, 2),
			indices: []int{2, 1, 1},
			value:   42,
		},
	}

	for _, c := range cases {
		func() {
			defer func() {
				if r := recover(); r != nil {
					return
				}

				t.Errorf("unexpected panic for indices %v", c.indices)
			}()

			c.v.AddAt(c.indices, c.value)
			t.Fail()
		}()
	}
}

func TestReshape_invalid(t *testing.T) {
	cases := []struct {
		v     *tensor.Tensor[int]
		shape []int
	}{
		{
			v: tensor.New([]int{2, 2}, []int{
				1, 2,
				3, 4,
			}),
			shape: []int{10, 10},
		},
		{
			v:     tensor.New([]int{2, 2}, []int{1, 2, 3, 4}),
			shape: []int{-1, -1},
		},
		{
			v:     tensor.New([]int{2, 2}, []int{1, 2, 3, 4}),
			shape: []int{3, -1},
		},
	}

	for _, c := range cases {
		func() {
			defer func() {
				if r := recover(); r != nil {
					return
				}

				t.Errorf("unexpected panic for shape %v", c)
			}()

			_ = tensor.Reshape(c.v, c.shape...)
			t.Fail()
		}()
	}
}

func TestMean_invalid(t *testing.T) {
	cases := []struct {
		v    *tensor.Tensor[float32]
		axes []int
	}{
		{v: tensor.Zeros[float32](1, 4), axes: []int{10}},
		{v: tensor.Zeros[float32](1, 4), axes: []int{0, 0}},
	}

	for _, c := range cases {
		func() {
			defer func() {
				if r := recover(); r != nil {
					return
				}

				t.Errorf("unexpected panic for axes %v", c.axes)
			}()

			_ = tensor.Mean(c.v, c.axes...)
			t.Fail()
		}()
	}
}

func TestVariance_invalid(t *testing.T) {
	cases := []struct {
		v    *tensor.Tensor[float32]
		axes []int
	}{
		{v: tensor.Zeros[float32](1, 4), axes: []int{10}},
	}

	for _, c := range cases {
		func() {
			defer func() {
				if r := recover(); r != nil {
					return
				}

				t.Errorf("unexpected panic for axes %v", c.axes)
			}()

			_ = tensor.Variance(c.v, c.axes...)
			t.Fail()
		}()
	}
}

func TestTake_invalid(t *testing.T) {
	cases := []struct {
		v       *tensor.Tensor[int]
		indices []int
		axis    int
	}{
		{
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axis:    2,
			indices: []int{0},
		},
		{
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axis:    -3,
			indices: []int{0},
		},
		{
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axis:    1,
			indices: []int{3},
		},
		{
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axis:    1,
			indices: []int{-4},
		},
	}

	for _, c := range cases {
		func() {
			defer func() {
				if r := recover(); r != nil {
					return
				}

				t.Errorf("unexpected panic for axis %d and indices %v", c.axis, c.indices)
			}()

			_ = tensor.Take(c.v, c.axis, c.indices)
			t.Fail()
		}()
	}
}

func TestScatterAdd_invalid(t *testing.T) {
	cases := []struct {
		v, w    *tensor.Tensor[int]
		indices []int
		axis    int
	}{
		{
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			w: tensor.New([]int{2, 2}, []int{
				10, 20,
				30, 40,
			}),
			axis:    2,
			indices: []int{0, 1},
		},
		{
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			w: tensor.New([]int{2, 2}, []int{
				10, 20,
				30, 40,
			}),
			axis:    -3,
			indices: []int{0, 1},
		},
		{
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axis:    2,
			indices: []int{},
		},
		{
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			w: tensor.New([]int{2, 2}, []int{
				10, 20,
				30, 40,
			}),
			axis:    1,
			indices: []int{3, 0},
		},
		{
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			w: tensor.New([]int{2, 2}, []int{
				10, 20,
				30, 40,
			}),
			axis:    1,
			indices: []int{-4, 0},
		},
		{
			v: tensor.New([]int{2, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			w: tensor.New([]int{2, 3}, []int{
				10, 20, 30,
				40, 50, 60,
			}),
			axis:    1,
			indices: []int{1, 1, 3, 1},
		},
	}

	for _, c := range cases {
		func() {
			defer func() {
				if r := recover(); r != nil {
					return
				}

				t.Errorf("unexpected panic for axis %d and indices %v", c.axis, c.indices)
			}()

			_ = tensor.ScatterAdd(c.v, c.w, c.axis, c.indices)
			t.Fail()
		}()
	}
}

func TestArgmax_invalid(t *testing.T) {
	cases := []struct {
		in   *tensor.Tensor[int]
		axis int
	}{
		{in: tensor.New([]int{2, 3}, []int{
			1, 2, 3,
			4, 5, 6,
		}), axis: 2},
		{in: tensor.New([]int{2, 3}, []int{
			1, 2, 3,
			4, 5, 6,
		}), axis: -3},
	}

	for _, c := range cases {
		func() {
			defer func() {
				if r := recover(); r != nil {
					return
				}

				t.Errorf("unexpected panic for axis %d", c.axis)
			}()

			_ = tensor.Argmax(c.in, c.axis)
			t.Fail()
		}()
	}
}

func TestTranspose_invalid(t *testing.T) {
	cases := []struct {
		v    *tensor.Tensor[int]
		axes []int
	}{
		{v: tensor.Zeros[int](2, 3), axes: []int{0, 0}},
		{v: tensor.Zeros[int](2, 3), axes: []int{0, -3}},
		{v: tensor.Zeros[int](2, 3), axes: []int{0, 3}},
		{v: tensor.Zeros[int](2, 3), axes: []int{0, 1, 2}},
	}

	for _, c := range cases {
		func() {
			defer func() {
				if r := recover(); r != nil {
					return
				}

				t.Errorf("unexpected panic for axes %v", c.axes)
			}()

			_ = tensor.Transpose(c.v, c.axes...)
			t.Fail()
		}()
	}
}

func TestFlip_invalid(t *testing.T) {
	cases := []struct {
		v    *tensor.Tensor[int]
		axes []int
	}{
		{v: tensor.Zeros[int](2, 3), axes: []int{0, -3}},
		{v: tensor.Zeros[int](2, 3), axes: []int{2}},
	}

	for _, c := range cases {
		func() {
			defer func() {
				if r := recover(); r != nil {
					return
				}

				t.Errorf("unexpected panic for axes %v", c.axes)
			}()

			_ = tensor.Flip(c.v, c.axes...)
			t.Fail()
		}()
	}
}

func TestSqueeze_invalid(t *testing.T) {
	cases := []struct {
		v    *tensor.Tensor[int]
		axes []int
	}{
		{v: tensor.Zeros[int](1, 3), axes: []int{0, -10}},
		{v: tensor.Zeros[int](1, 3), axes: []int{0, 10}},
		{
			// axis 1 length is not 1
			v: tensor.New([]int{1, 2, 1, 3}, []int{
				1, 2, 3,
				4, 5, 6,
			}),
			axes: []int{1},
		},
	}

	for _, c := range cases {
		func() {
			defer func() {
				if r := recover(); r != nil {
					return
				}

				t.Errorf("unexpected panic for axes %v", c.axes)
			}()

			_ = tensor.Squeeze(c.v, c.axes...)
			t.Fail()
		}()
	}
}

func TestBroadcastTo_invalid(t *testing.T) {
	cases := []struct {
		v     *tensor.Tensor[int]
		shape []int
	}{
		{v: tensor.Zeros[int](2, 3), shape: []int{2}},
		{v: tensor.Zeros[int](2, 3), shape: []int{0, 0}},
	}

	for _, c := range cases {
		func() {
			defer func() {
				if r := recover(); r != nil {
					return
				}

				t.Errorf("unexpected panic for shape %v", c.shape)
			}()

			_ = tensor.BroadcastTo(c.v, c.shape...)
			t.Fail()
		}()
	}
}

func TestUnsqueeze_invalid(t *testing.T) {
	cases := []struct {
		v    *tensor.Tensor[int]
		axis int
	}{
		{v: tensor.Zeros[int](2, 3), axis: -4},
		{v: tensor.Zeros[int](2, 3), axis: 3},
	}

	for _, c := range cases {
		func() {
			defer func() {
				if r := recover(); r != nil {
					return
				}

				t.Errorf("unexpected panic for axis %v", c.axis)
			}()

			_ = tensor.Unsqueeze(c.v, c.axis)
			t.Fail()
		}()
	}
}

func TestBroadcast_invalid(t *testing.T) {
	cases := []struct {
		v1, v2 *tensor.Tensor[int]
	}{
		{v1: tensor.Zeros[int](2, 3), v2: tensor.Zeros[int](3, 2)},
	}

	for _, c := range cases {
		func() {
			defer func() {
				if r := recover(); r != nil {
					return
				}

				t.Errorf("unexpected panic for shapes %v and %v", c.v1.Shape, c.v2.Shape)
			}()

			_, _ = tensor.Broadcast(c.v1, c.v2)
			t.Fail()
		}()
	}
}

func TestConcat_invalid(t *testing.T) {
	cases := []struct {
		x    []*tensor.Tensor[int]
		axis int
	}{
		{
			// scalar
			x: []*tensor.Tensor[int]{
				tensor.New(nil, []int{1}),
				tensor.New(nil, []int{2}),
			},
			axis: 0,
		},
		{
			// number of dimensions mismatch
			x: []*tensor.Tensor[int]{
				tensor.New([]int{2, 3}, []int{
					1, 2, 3,
					4, 5, 6,
				}),
				tensor.New([]int{3}, []int{
					7, 8, 9,
				}),
			},
			axis: 0,
		},
		{
			// shape mismatch
			x: []*tensor.Tensor[int]{
				tensor.New([]int{2, 3}, []int{
					1, 2, 3,
					4, 5, 6,
				}),
				tensor.New([]int{1, 4}, []int{
					7, 8, 9, 10,
				}),
			},
			axis: 0,
		},
		{
			// axis out of range
			x: []*tensor.Tensor[int]{
				tensor.New([]int{2, 3}, []int{
					1, 2, 3,
					4, 5, 6,
				}),
				tensor.New([]int{1, 3}, []int{
					7, 8, 9,
				}),
			},
			axis: 2,
		},
	}

	for _, c := range cases {
		func() {
			defer func() {
				if r := recover(); r != nil {
					return
				}

				t.Errorf("unexpected panic for axis %d", c.axis)
			}()

			_ = tensor.Concat(c.x, c.axis)
			t.Fail()
		}()
	}
}

func TestStack_invalid(t *testing.T) {
	cases := []struct {
		x    []*tensor.Tensor[int]
		axis int
	}{
		{
			// axis out of range
			x: []*tensor.Tensor[int]{
				tensor.New([]int{2, 3}, []int{
					1, 2, 3,
					4, 5, 6,
				}),
				tensor.New([]int{2, 3}, []int{
					7, 8, 9,
					10, 11, 12,
				}),
			},
			axis: 3,
		},
		{
			// shape mismatch
			x: []*tensor.Tensor[int]{
				tensor.New([]int{2, 3}, []int{
					1, 2, 3,
					4, 5, 6,
				}),
				tensor.New([]int{1, 3}, []int{
					7, 8, 9,
				}),
			},
			axis: 0,
		},
	}

	for _, c := range cases {
		func() {
			defer func() {
				if r := recover(); r != nil {
					return
				}

				t.Errorf("unexpected panic for axis %d", c.axis)
			}()

			_ = tensor.Stack(c.x, c.axis)
			t.Fail()
		}()
	}
}

func TestSplit_invalid(t *testing.T) {
	cases := []struct {
		v    *tensor.Tensor[int]
		size []int
		axis int
	}{
		{
			// axis out of range
			v:    tensor.Zeros[int](2, 3),
			size: []int{1, 1},
			axis: 10,
		},
		{
			// axis out of range
			v:    tensor.Zeros[int](2, 3),
			size: []int{10, 10},
			axis: 0,
		},
	}

	for _, c := range cases {
		func() {
			defer func() {
				if r := recover(); r != nil {
					return
				}

				t.Errorf("unexpected panic for size=%d and axis %d", c.size, c.axis)
			}()

			_ = tensor.Split(c.v, c.size, c.axis)
			t.Fail()
		}()
	}
}

func TestTile_invalid(t *testing.T) {
	cases := []struct {
		v    *tensor.Tensor[int]
		n    int
		axis int
	}{
		{v: tensor.Zeros[int](2, 3), n: 2, axis: -3},
		{v: tensor.Zeros[int](2, 3), n: 2, axis: 2},
		{v: tensor.Zeros[int](2, 3), n: 0, axis: 1},
	}

	for _, c := range cases {
		func() {
			defer func() {
				if r := recover(); r != nil {
					return
				}

				t.Errorf("unexpected panic for n=%d and axis %d", c.n, c.axis)
			}()

			_ = tensor.Tile(c.v, c.n, c.axis)
			t.Fail()
		}()
	}
}

func TestRepeat_invalid(t *testing.T) {
	cases := []struct {
		v    *tensor.Tensor[int]
		n    int
		axis int
	}{
		{v: tensor.Zeros[int](2, 3), n: 2, axis: -3},
		{v: tensor.Zeros[int](2, 3), n: 2, axis: 2},
		{v: tensor.Zeros[int](2, 3), n: 0, axis: 1},
	}

	for _, c := range cases {
		func() {
			defer func() {
				if r := recover(); r != nil {
					return
				}

				t.Errorf("unexpected panic for n=%d and axis %d", c.n, c.axis)
			}()

			_ = tensor.Repeat(c.v, c.n, c.axis)
			t.Fail()
		}()
	}
}

func TestFlatIndex_invalid(t *testing.T) {
	cases := []struct {
		v       *tensor.Tensor[int]
		indices []int
	}{
		{v: tensor.Zeros[int](2, 3), indices: []int{1}},
		{v: tensor.Zeros[int](2, 3), indices: []int{2, 3, 4}},
		{v: tensor.Zeros[int](2, 3), indices: []int{-1, 0}},
		{v: tensor.Zeros[int](2, 3), indices: []int{2, 0}},
		{v: tensor.Zeros[int](2, 3), indices: []int{0, 3}},
	}

	for _, c := range cases {
		func() {
			defer func() {
				if r := recover(); r != nil {
					return
				}

				t.Errorf("unexpected panic for indices %v", c.indices)
			}()

			_ = tensor.FlatIndex(c.v, c.indices...)
			t.Fail()
		}()
	}
}

func TestReduce_invalid(t *testing.T) {
	cases := []struct {
		v       *tensor.Tensor[int]
		indices []int
	}{
		{v: tensor.Zeros[int](1, 4), indices: []int{10}},
		{v: tensor.Zeros[int](1, 4), indices: []int{0, 0}},
	}

	for _, c := range cases {
		func() {
			defer func() {
				if r := recover(); r != nil {
					return
				}

				t.Errorf("unexpected panic for indices %v", c.indices)
			}()

			_ = tensor.Reduce(c.v, 0, func(a, b int) int { return a + b }, c.indices...)
			t.Fail()
		}()
	}
}

func TestMinimum(t *testing.T) {
	cases := []struct {
		v, w *tensor.Tensor[int]
		y    *tensor.Tensor[int]
		mask *tensor.Tensor[float32]
	}{
		{
			v:    tensor.New([]int{2, 2}, []int{1, 5, 3, 2}),
			w:    tensor.New([]int{2, 2}, []int{2, 4, 3, 8}),
			y:    tensor.New([]int{2, 2}, []int{1, 4, 3, 2}),
			mask: tensor.New([]int{2, 2}, []float32{1, 0, 1, 1}),
		},
		{
			v:    tensor.New([]int{2, 2}, []int{1, 5, 3, 2}),
			w:    tensor.New([]int{2}, []int{2, 4}),
			y:    tensor.New([]int{2, 2}, []int{1, 4, 2, 2}),
			mask: tensor.New([]int{2, 2}, []float32{1, 0, 0, 1}),
		},
		{
			v:    tensor.New([]int{3}, []int{1, 2, 3}),
			w:    tensor.New([]int{3}, []int{1, 1, 3}),
			y:    tensor.New([]int{3}, []int{1, 1, 3}),
			mask: tensor.New([]int{3}, []float32{1, 0, 1}),
		},
	}

	for _, c := range cases {
		y, mask := tensor.Minimum[int, float32](c.v, c.w)

		if !tensor.EqualAll(y, c.y) {
			t.Errorf("y = %v, want %v", y, c.y)
		}

		if !tensor.IsCloseAll(mask, c.mask) {
			t.Errorf("mask = %v, want %v", mask, c.mask)
		}
	}
}
