package org.tslearn.decomposition;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class FixedOriginPCATest {
    private final double[][] data={{10,20,30},{12,20,30},{14,20,30}};
    @Test void usesTheSimulationPointWithoutRecenteringResiduals() {
        double[] origin=data[0].clone();
        var model=PCAModel.fitAbout(data,1,origin);
        assertArrayEquals(data[0],model.mean(),0);
        assertArrayEquals(new double[]{0},model.project(data[0]),1e-10);
        for(double[] row:data)assertArrayEquals(row,model.reconstruct(model.project(row),3),1e-9);
        assertEquals(1,model.varianceRatio()[0],1e-12);
        origin[0]=999;assertEquals(10,model.mean()[0]);
        assertEquals(12,PCAModel.fit(data,1).mean()[0]);
    }
    @Test void batchedAndSvdAgreeAndKeepTheFixedOrigin() {
        var dense=PCAModel.fitAboutVariance(data,.95,data[0]);
        var batch=PCAModel.fitBatchedAboutVariance(3,3,.95,2,i->data[i],n->{},data[0]);
        assertArrayEquals(dense.mean(),batch.mean(),0);
        assertArrayEquals(dense.eigenvalues(),batch.eigenvalues(),1e-9);
        for(double[] row:data)assertArrayEquals(dense.reconstruct(dense.project(row),3),batch.reconstruct(batch.project(row),3),1e-9);
    }
    @Test void newPartialSimulationPointChangesWeightsAgainstTheTrainingOrigin() {
        var model=PCAModel.fitAbout(data,1,data[0]);
        var weights=model.weights(new double[]{13},false,"linear");
        assertArrayEquals(new double[]{13,20,30},model.reconstruct(weights,3),1e-9);
    }
    @Test void validatesFixedOriginsAndZeroResidualEnergy() {
        assertThrows(IllegalArgumentException.class,()->PCAModel.fitAbout(data,1,new double[]{1}));
        assertThrows(IllegalArgumentException.class,()->PCAModel.fitAbout(data,1,new double[]{Double.NaN,1,2}));
        var constant=PCAModel.fitAboutVariance(new double[][]{{1,2},{1,2}},.95,new double[]{1,2});
        assertArrayEquals(new double[]{1,2},constant.reconstruct(new double[]{0},2));
        assertTrue(Double.isNaN(constant.varianceRatio()[0]));
    }
}
