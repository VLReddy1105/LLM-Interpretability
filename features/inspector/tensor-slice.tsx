import { interpolateRdBu, scaleSequential } from "d3";
import { MOCK_Q_SLICE, MOCK_WORDS } from "@/features/visualizer/mock-trace";

const color = scaleSequential(interpolateRdBu).domain([1, -1]);

export function TensorSlice() {
  return (
    <div className="tensor-slice">
      <div className="tensor-slice-head"><span>Query matrix · head 7</span><code>[5, 64] slice</code></div>
      <div className="tensor-grid" role="table" aria-label="Query matrix slice">
        <div className="tensor-row tensor-header" role="row"><span />{MOCK_Q_SLICE[0].map((_, index) => <code key={index}>d{index}</code>)}</div>
        {MOCK_Q_SLICE.map((row, rowIndex) => (
          <div className="tensor-row" role="row" key={MOCK_WORDS[rowIndex]}>
            <strong>{MOCK_WORDS[rowIndex]}</strong>
            {row.map((value, columnIndex) => <code key={columnIndex} style={{ background: color(value) }}>{value.toFixed(3)}</code>)}
          </div>
        ))}
      </div>
      <p className="data-note">Showing 6 of 64 dimensions from fixture data. Full tensors are fetched as slices in real trace mode.</p>
    </div>
  );
}
