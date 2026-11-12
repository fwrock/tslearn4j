package org.tslearn.clustering;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.tslearn.preprocessing.TimeSeriesScalerMeanVariance;
import org.tslearn.utils.EmptyClusterException;
import org.tslearn.utils.MatrixUtils;
import static org.junit.jupiter.api.Assertions.*;

class KShapeParallelTest {
    @ParameterizedTest
    @ValueSource(ints = {32, 128})
    void sequentialAndParallelFitsAndPredictionsMatch(int length) {
        double[][] data = new double[36][length];
        for (int i = 0; i < data.length; i++) {
            for (int j = 0; j < length; j++) {
                double t = 2 * Math.PI * j / length;
                data[i][j] = Math.sin((i % 3 + 1) * t + .03 * i)
                        + .1 * Math.cos(5 * t + i);
            }
        }
        var x = new TimeSeriesScalerMeanVariance().fitTransform(MatrixUtils.toTimeSeriesDataset(data));
        for (Object init : new Object[]{"random", new org.apache.commons.math3.linear.RealMatrix[]{x[0], x[1], x[2]}}) {
            int nInit = init instanceof String ? 3 : 1;
            var sequential = new KShape(3, 15, 1e-6, nInit, false, 42, init).fit(x);
            for (int workers : new int[]{2, 4}) {
                var parallel = new KShape(3, 15, 1e-6, nInit, false, 42, init, workers).fit(x);
                assertEquals(workers, parallel.getParallelism());
                assertArrayEquals(sequential.getLabels(), parallel.getLabels());
                assertEquals(sequential.getInertia(), parallel.getInertia());
                assertEquals(sequential.getNIter(), parallel.getNIter());
                for (int k = 0; k < 3; k++) {
                    assertArrayEquals(MatrixUtils.matrixToArray(sequential.getClusterCenters()[k]),
                            MatrixUtils.matrixToArray(parallel.getClusterCenters()[k]));
                }
                assertArrayEquals(sequential.predict(data), parallel.predict(data));
                // The pool is scoped to a call; the model remains reusable.
                parallel.fit(x);
                assertArrayEquals(sequential.getLabels(), parallel.getLabels());
            }
        }
    }

    @Test void validatesWorkerCountAndPreservesEmptyClusterFailure() {
        assertThrows(IllegalArgumentException.class,
                () -> new KShape(2, 10, 1e-6, 1, false, 42, "random", 0));
        assertEquals(1, new KShape().getParallelism());
        var model = new KShape(2, 10, 1e-6, 1, false, 42, "random", 3);
        assertThrows(EmptyClusterException.class,
                () -> model.fit(new double[][]{{1,1,1},{1,1,1},{1,1,1}}));
        assertFalse(model.isFitted());
    }
}
