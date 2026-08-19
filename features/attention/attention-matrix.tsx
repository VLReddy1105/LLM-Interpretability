import { interpolateYlGnBu, scaleSequential } from "d3";
import { MOCK_ATTENTION, MOCK_WORDS } from "@/features/visualizer/mock-trace";
import { useVisualizerStore } from "@/stores/use-visualizer-store";

const color = scaleSequential(interpolateYlGnBu).domain([0, 1]);

export function AttentionMatrix() {
  const hovered = useVisualizerStore((state) => state.hoveredMatrixCell);
  const setHovered = useVisualizerStore((state) => state.setHoveredMatrixCell);

  return (
    <div className="matrix-wrap">
      <div className="matrix-axis">Keys →</div>
      <table className="attention-table" aria-label="Attention probability matrix for layer 14 head 7">
        <thead><tr><th>Q \ K</th>{MOCK_WORDS.map((word) => <th key={word}>{word}</th>)}</tr></thead>
        <tbody>
          {MOCK_ATTENTION.map((row, rowIndex) => (
            <tr key={MOCK_WORDS[rowIndex]}>
              <th>{MOCK_WORDS[rowIndex]}</th>
              {row.map((value, columnIndex) => {
                const selected = hovered?.[0] === rowIndex && hovered?.[1] === columnIndex;
                const masked = columnIndex > rowIndex;
                return (
                  <td key={`${rowIndex}-${columnIndex}`}>
                    <button
                      type="button"
                      className={`${selected ? "is-hovered" : ""} ${masked ? "is-masked" : ""}`}
                      style={{ backgroundColor: masked ? "#f1f3f2" : color(value) }}
                      onMouseEnter={() => setHovered([rowIndex, columnIndex])}
                      onMouseLeave={() => setHovered(null)}
                      onFocus={() => setHovered([rowIndex, columnIndex])}
                      onBlur={() => setHovered(null)}
                      aria-label={`${MOCK_WORDS[rowIndex]} attends to ${MOCK_WORDS[columnIndex]} with weight ${value.toFixed(2)}${masked ? ", masked" : ""}`}
                    >{masked ? "×" : value.toFixed(2)}</button>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      {hovered && (
        <div className="matrix-readout">
          <strong>{MOCK_WORDS[hovered[0]]} → {MOCK_WORDS[hovered[1]]}</strong>
          <span>attention probability</span>
          <code>{MOCK_ATTENTION[hovered[0]][hovered[1]].toFixed(4)}</code>
        </div>
      )}
    </div>
  );
}
