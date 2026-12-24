package linalg

import (
	"fmt"
	"math"
	"sort"
)

// CSR represents a matrix in Compressed Sparse Row format.
type CSR struct {
	Rows   int
	Cols   int
	RowPtr []int
	ColIdx []int
	Values []float64
}

type triplet struct {
	row int
	col int
	val float64
}

// Builder accumulates sparse matrix entries (summing duplicates) and compiles them into CSR format.
type Builder struct {
	rows     int
	cols     int
	triplets []triplet
}

// NewBuilder creates a sparse matrix builder for a rows x cols matrix.
func NewBuilder(rows, cols int) *Builder {
	return &Builder{
		rows: rows,
		cols: cols,
	}
}

// Add accumulates val into entry (row, col). Exact zeros are ignored.
func (b *Builder) Add(row, col int, val float64) {
	if val == 0 {
		return
	}
	b.triplets = append(b.triplets, triplet{row: row, col: col, val: val})
}

// AddSymmetric accumulates a symmetric dense local matrix Ke (size n x n, row-major)
// into the global DOF indices dofs.
func (b *Builder) AddSymmetric(dofs []int, ke []float64) {
	n := len(dofs)
	for i := 0; i < n; i++ {
		ri := dofs[i]
		if ri < 0 {
			continue
		}
		rowOff := i * n
		for j := 0; j < n; j++ {
			cj := dofs[j]
			if cj < 0 {
				continue
			}
			v := ke[rowOff+j]
			if v != 0 {
				b.triplets = append(b.triplets, triplet{row: ri, col: cj, val: v})
			}
		}
	}
}

// Build finalizes the accumulated entries into a sorted CSR matrix with duplicates summed.
func (b *Builder) Build() *CSR {
	n := len(b.triplets)
	if n == 0 {
		return &CSR{
			Rows:   b.rows,
			Cols:   b.cols,
			RowPtr: make([]int, b.rows+1),
		}
	}

	// Sort triplets lexicographically by (row, col).
	sort.Slice(b.triplets, func(i, j int) bool {
		if b.triplets[i].row != b.triplets[j].row {
			return b.triplets[i].row < b.triplets[j].row
		}
		return b.triplets[i].col < b.triplets[j].col
	})

	rowPtr := make([]int, b.rows+1)
	colIdx := make([]int, 0, n)
	values := make([]float64, 0, n)

	curRow := b.triplets[0].row
	curCol := b.triplets[0].col
	curVal := b.triplets[0].val

	for i := 1; i < n; i++ {
		t := b.triplets[i]
		if t.row == curRow && t.col == curCol {
			curVal += t.val
		} else {
			if curVal != 0 {
				rowPtr[curRow+1]++
				colIdx = append(colIdx, curCol)
				values = append(values, curVal)
			}
			curRow = t.row
			curCol = t.col
			curVal = t.val
		}
	}
	if curVal != 0 {
		rowPtr[curRow+1]++
		colIdx = append(colIdx, curCol)
		values = append(values, curVal)
	}

	for r := 0; r < b.rows; r++ {
		rowPtr[r+1] += rowPtr[r]
	}

	return &CSR{
		Rows:   b.rows,
		Cols:   b.cols,
		RowPtr: rowPtr,
		ColIdx: colIdx,
		Values: values,
	}
}

// NNZ returns the number of stored non-zero entries.
func (m *CSR) NNZ() int {
	return len(m.Values)
}

// At returns the value at (row, col), or 0 if not stored.
func (m *CSR) At(row, col int) float64 {
	start, end := m.RowPtr[row], m.RowPtr[row+1]
	// Binary search within sorted column indices.
	lo, hi := start, end-1
	for lo <= hi {
		mid := (lo + hi) / 2
		c := m.ColIdx[mid]
		if c == col {
			return m.Values[mid]
		}
		if c < col {
			lo = mid + 1
		} else {
			hi = mid - 1
		}
	}
	return 0
}

// MulVec computes dst = m * x. dst may not alias x.
func (m *CSR) MulVec(x, dst []float64) {
	for r := 0; r < m.Rows; r++ {
		var sum float64
		start, end := m.RowPtr[r], m.RowPtr[r+1]
		for k := start; k < end; k++ {
			sum += m.Values[k] * x[m.ColIdx[k]]
		}
		dst[r] = sum
	}
}

// Diagonal extracts the main diagonal of a square CSR matrix.
func (m *CSR) Diagonal() []float64 {
	n := m.Rows
	if m.Cols < n {
		n = m.Cols
	}
	d := make([]float64, n)
	for r := 0; r < n; r++ {
		d[r] = m.At(r, r)
	}
	return d
}

// ExtractSubmatrix returns the principal submatrix indexed by indices:
// out[i, j] = m[indices[i], indices[j]].
func (m *CSR) ExtractSubmatrix(indices []int) *CSR {
	nf := len(indices)
	inv := make([]int, m.Rows)
	for i := range inv {
		inv[i] = -1
	}
	for newIdx, oldIdx := range indices {
		inv[oldIdx] = newIdx
	}

	rowPtr := make([]int, nf+1)
	colIdx := make([]int, 0, len(m.Values))
	values := make([]float64, 0, len(m.Values))

	for newRow, oldRow := range indices {
		start, end := m.RowPtr[oldRow], m.RowPtr[oldRow+1]
		for k := start; k < end; k++ {
			newCol := inv[m.ColIdx[k]]
			if newCol >= 0 {
				colIdx = append(colIdx, newCol)
				values = append(values, m.Values[k])
			}
		}
		rowPtr[newRow+1] = len(colIdx)
	}

	// Ensure columns in each row are sorted (indices might not be ascending).
	for r := 0; r < nf; r++ {
		start, end := rowPtr[r], rowPtr[r+1]
		if !isSortedInts(colIdx[start:end]) {
			sortRow(colIdx[start:end], values[start:end])
		}
	}

	return &CSR{
		Rows:   nf,
		Cols:   nf,
		RowPtr: rowPtr,
		ColIdx: colIdx,
		Values: values,
	}
}

// ExtractBlock returns the rectangular submatrix out[i, j] = m[rowIndices[i], colIndices[j]].
func (m *CSR) ExtractBlock(rowIndices, colIndices []int) *CSR {
	nr := len(rowIndices)
	nc := len(colIndices)
	invCol := make([]int, m.Cols)
	for i := range invCol {
		invCol[i] = -1
	}
	for newC, oldC := range colIndices {
		invCol[oldC] = newC
	}

	rowPtr := make([]int, nr+1)
	colIdx := make([]int, 0)
	values := make([]float64, 0)

	for newR, oldR := range rowIndices {
		start, end := m.RowPtr[oldR], m.RowPtr[oldR+1]
		for k := start; k < end; k++ {
			newC := invCol[m.ColIdx[k]]
			if newC >= 0 {
				colIdx = append(colIdx, newC)
				values = append(values, m.Values[k])
			}
		}
		rowPtr[newR+1] = len(colIdx)
	}

	for r := 0; r < nr; r++ {
		start, end := rowPtr[r], rowPtr[r+1]
		if !isSortedInts(colIdx[start:end]) {
			sortRow(colIdx[start:end], values[start:end])
		}
	}

	return &CSR{
		Rows:   nr,
		Cols:   nc,
		RowPtr: rowPtr,
		ColIdx: colIdx,
		Values: values,
	}
}

// PermuteSymmetric returns P * m * P^T where perm[newIdx] = oldIdx.
func (m *CSR) PermuteSymmetric(perm []int) *CSR {
	return m.ExtractSubmatrix(perm)
}

// Bandwidth returns the half-bandwidth max_{A_ij != 0} |i - j|.
func (m *CSR) Bandwidth() int {
	bw := 0
	for r := 0; r < m.Rows; r++ {
		for k := m.RowPtr[r]; k < m.RowPtr[r+1]; k++ {
			d := r - m.ColIdx[k]
			if d < 0 {
				d = -d
			}
			if d > bw {
				bw = d
			}
		}
	}
	return bw
}

// ProfileSize returns the total skyline storage size for the lower triangle.
func (m *CSR) ProfileSize() int {
	total := 0
	for r := 0; r < m.Rows; r++ {
		first := r
		for k := m.RowPtr[r]; k < m.RowPtr[r+1]; k++ {
			c := m.ColIdx[k]
			if c < first {
				first = c
			}
		}
		total += (r - first + 1)
	}
	return total
}

// RCMOrder computes a Reverse Cuthill-McKee ordering perm (where perm[newIdx] = oldIdx)
// to reduce matrix bandwidth and skyline profile for symmetric sparse matrices.
func RCMOrder(m *CSR) []int {
	n := m.Rows
	if n <= 2 {
		p := make([]int, n)
		for i := range p {
			p[i] = i
		}
		return p
	}

	// Build undirected adjacency list (excluding self-loops).
	adj := make([][]int, n)
	deg := make([]int, n)
	for r := 0; r < n; r++ {
		for k := m.RowPtr[r]; k < m.RowPtr[r+1]; k++ {
			c := m.ColIdx[k]
			if c != r {
				adj[r] = append(adj[r], c)
			}
		}
		deg[r] = len(adj[r])
	}
	for r := 0; r < n; r++ {
		sort.Slice(adj[r], func(i, j int) bool {
			di, dj := deg[adj[r][i]], deg[adj[r][j]]
			if di != dj {
				return di < dj
			}
			return adj[r][i] < adj[r][j]
		})
	}

	visited := make([]bool, n)
	order := make([]int, 0, n)
	queue := make([]int, 0, n)

	for len(order) < n {
		// Pick unvisited vertex of minimum degree as start node, then refine via pseudo-peripheral search.
		start := -1
		minDeg := n + 1
		for i := 0; i < n; i++ {
			if !visited[i] && deg[i] < minDeg {
				minDeg = deg[i]
				start = i
			}
		}
		if start < 0 {
			break
		}
		start = pseudoPeripheral(start, adj, deg, visited)

		visited[start] = true
		queue = append(queue[:0], start)
		for head := 0; head < len(queue); head++ {
			u := queue[head]
			order = append(order, u)
			for _, v := range adj[u] {
				if !visited[v] {
					visited[v] = true
					queue = append(queue, v)
				}
			}
		}
	}

	// Reverse the Cuthill-McKee ordering.
	for i, j := 0, len(order)-1; i < j; i, j = i+1, j-1 {
		order[i], order[j] = order[j], order[i]
	}
	return order
}

func pseudoPeripheral(start int, adj [][]int, deg []int, globalVisited []bool) int {
	n := len(adj)
	dist := make([]int, n)
	queue := make([]int, 0, 64)
	cur := start
	prevEcc := -1

	for iter := 0; iter < 5; iter++ {
		for i := range dist {
			dist[i] = -1
		}
		dist[cur] = 0
		queue = append(queue[:0], cur)
		maxDist := 0
		for head := 0; head < len(queue); head++ {
			u := queue[head]
			for _, v := range adj[u] {
				if !globalVisited[v] && dist[v] == -1 {
					dist[v] = dist[u] + 1
					if dist[v] > maxDist {
						maxDist = dist[v]
					}
					queue = append(queue, v)
				}
			}
		}
		if maxDist <= prevEcc {
			break
		}
		prevEcc = maxDist
		// Choose vertex in the last level with minimum degree.
		next := cur
		minD := n + 1
		for _, u := range queue {
			if dist[u] == maxDist && deg[u] < minD {
				minD = deg[u]
				next = u
			}
		}
		cur = next
	}
	return cur
}

// ToDense returns a dense row-major representation (for debugging and small-matrix tests).
func (m *CSR) ToDense() []float64 {
	d := make([]float64, m.Rows*m.Cols)
	for r := 0; r < m.Rows; r++ {
		off := r * m.Cols
		for k := m.RowPtr[r]; k < m.RowPtr[r+1]; k++ {
			d[off+m.ColIdx[k]] = m.Values[k]
		}
	}
	return d
}

// Dot returns the Euclidean inner product x . y.
func Dot(x, y []float64) float64 {
	var sum float64
	for i := range x {
		sum += x[i] * y[i]
	}
	return sum
}

// Norm2 returns the Euclidean 2-norm ||x||_2.
func Norm2(x []float64) float64 {
	return math.Sqrt(Dot(x, x))
}

// MaxAbsDiff returns max_i |x[i] - y[i]|.
func MaxAbsDiff(x, y []float64) float64 {
	var m float64
	for i := range x {
		if d := math.Abs(x[i] - y[i]); d > m {
			m = d
		}
	}
	return m
}

func isSortedInts(a []int) bool {
	for i := 1; i < len(a); i++ {
		if a[i] < a[i-1] {
			return false
		}
	}
	return true
}

func sortRow(cols []int, vals []float64) {
	// Insertion sort is fast for typical FEA row degrees (4..30).
	for i := 1; i < len(cols); i++ {
		c, v := cols[i], vals[i]
		j := i - 1
		for j >= 0 && cols[j] > c {
			cols[j+1] = cols[j]
			vals[j+1] = vals[j]
			j--
		}
		cols[j+1] = c
		vals[j+1] = v
	}
}

// CheckSymmetric verifies that |A_ij - A_ji| <= tol for all stored entries.
func (m *CSR) CheckSymmetric(tol float64) error {
	if m.Rows != m.Cols {
		return fmt.Errorf("matrix is not square (%dx%d)", m.Rows, m.Cols)
	}
	for r := 0; r < m.Rows; r++ {
		for k := m.RowPtr[r]; k < m.RowPtr[r+1]; k++ {
			c := m.ColIdx[k]
			v := m.Values[k]
			vt := m.At(c, r)
			if math.Abs(v-vt) > tol {
				return fmt.Errorf("asymmetry at (%d,%d): %g vs %g", r, c, v, vt)
			}
		}
	}
	return nil
}
