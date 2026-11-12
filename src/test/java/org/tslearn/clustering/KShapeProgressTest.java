package org.tslearn.clustering;

import org.junit.jupiter.api.Test;
import org.tslearn.preprocessing.TimeSeriesScalerMeanVariance;
import org.tslearn.utils.MatrixUtils;
import java.util.ArrayList;
import java.util.concurrent.CancellationException;
import static org.junit.jupiter.api.Assertions.*;

class KShapeProgressTest {
    private org.apache.commons.math3.linear.RealMatrix[] data() {
        double[][] values = new double[12][24];
        for (int i = 0; i < values.length; i++)
            for (int j = 0; j < values[i].length; j++)
                values[i][j] = Math.sin((i % 2 + 1) * 2 * Math.PI * j / 24 + .01 * i);
        return new TimeSeriesScalerMeanVariance().fitTransform(MatrixUtils.toTimeSeriesDataset(values));
    }

    @Test void reportsMilestonesWithoutChangingTheFit() {
        var x = data();
        var initial = new org.apache.commons.math3.linear.RealMatrix[]{x[0], x[1]};
        var baseline = new KShape(2, 4, 1e-6, 1, false, 42, initial).fit(x);
        var messages = new ArrayList<String>();
        var measurements = new ArrayList<KShape.FitProgress>();
        var driver = Thread.currentThread();
        var observed = new KShape(2, 4, 1e-6, 1, false, 42, initial)
                .setProgressListener(message -> {
                    assertSame(driver, Thread.currentThread());
                    messages.add(message);
                }).setMetricsListener(measurements::add).fit(x);
        assertTrue(measurements.stream().anyMatch(e -> e.phase().equals("centroid_decomposition") && e.starting()));
        assertTrue(measurements.stream().anyMatch(e -> e.phase().equals("assignment") && e.completed() == x.length));
        assertTrue(measurements.stream().allMatch(e -> e.completed() >= 0 && e.completed() <= e.total()));
        assertArrayEquals(baseline.getLabels(), observed.getLabels());
        assertEquals(baseline.getInertia(), observed.getInertia());
        assertEquals(baseline.getNIter(), observed.getNIter());
        for (int k = 0; k < 2; k++)
            assertArrayEquals(MatrixUtils.matrixToArray(baseline.getClusterCenters()[k]),
                    MatrixUtils.matrixToArray(observed.getClusterCenters()[k]));
        assertTrue(messages.stream().anyMatch(s -> s.startsWith("Iteration 1/4 started")));
        assertTrue(messages.stream().anyMatch(s -> s.startsWith("Centroid 1/2:")));
        assertTrue(messages.stream().anyMatch(s -> s.startsWith("Assignment completed; inertia=")));
        assertTrue(messages.get(messages.size() - 1).startsWith("Fit completed; inertia="));
    }

    @Test void permitsCancellationBetweenNumericalSteps() {
        var x = data();
        var model = new KShape(2, 4, 1e-6, 1, false, 42,
                new org.apache.commons.math3.linear.RealMatrix[]{x[0], x[1]});
        model.setProgressListener(message -> {
            if (message.startsWith("Centroid 1/2:")) throw new CancellationException("stop");
        });
        assertThrows(CancellationException.class, () -> model.fit(x));
        assertFalse(model.isFitted());
    }
}
