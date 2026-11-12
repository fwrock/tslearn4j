package org.tslearn.metrics;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.tslearn.utils.MatrixUtils;
import org.tslearn.utils.ParallelRows;
import static org.junit.jupiter.api.Assertions.*;

class CrossCorrelationParallelTest {
    @ParameterizedTest
    @ValueSource(ints = {1, 32, 128})
    void correlationAndAlignmentMatchIncludingZeroNormsAndTies(int length) {
        double[][] data = new double[9][length];
        for (int i = 1; i < data.length; i++)
            for (int j = 0; j < length; j++)
                data[i][j] = i == 1 ? 1 : Math.sin(.2 * j * i);
        var x = MatrixUtils.toTimeSeriesDataset(data);
        double[] norms = MatrixUtils.computeNorms(x);
        try (var rows = new ParallelRows(3)) {
            for (boolean self : new boolean[]{false, true}) {
                var expected = CrossCorrelation.cdistNormalizedCC(x, x, norms, norms, self);
                var actual = CrossCorrelation.cdistNormalizedCC(x, x, norms, norms, self, rows);
                for (int i = 0; i < x.length; i++) assertArrayEquals(expected[i], actual[i]);
            }
            for (int reference : new int[]{0, 1, 2}) {
                var expected = CrossCorrelation.yShiftedSbdVec(x[reference], x, -1, norms);
                var actual = CrossCorrelation.yShiftedSbdVec(x[reference], x, -1, norms, rows);
                for (int i = 0; i < x.length; i++)
                    assertArrayEquals(MatrixUtils.matrixToArray(expected[i]), MatrixUtils.matrixToArray(actual[i]));
            }
        }
    }
}
