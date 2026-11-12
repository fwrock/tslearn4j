package org.tslearn.decomposition;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;
import java.util.ArrayList;

class BatchedPCATest {
    @Test void matchesSvdEigenvaluesProjectionAndReconstructionAcrossBatches() {
        double[][] x=new double[47][9];
        for(int i=0;i<x.length;i++)for(int j=0;j<9;j++)x[i][j]=Math.sin(i*.2+j*.3)+Math.cos(i*.7-j*.4)+i*.03;
        var reference=PCAModel.fit(x,3);
        var progress=new ArrayList<Long>();
        var actual=PCAModel.fitBatched(x.length,9,3,7,i->x[i],progress::add);
        assertEquals(94L,progress.get(progress.size()-1));
        assertArrayEquals(reference.mean(),actual.mean(),1e-12);
        assertArrayEquals(reference.eigenvalues(),actual.eigenvalues(),1e-9);
        assertArrayEquals(reference.varianceRatio(),actual.varianceRatio(),1e-9);
        for(int k=0;k<3;k++)assertArrayEquals(reference.components()[k],actual.components()[k],1e-9);
        for(double[] row:x)assertArrayEquals(reference.project(row),actual.project(row),1e-9);
    }
    @Test void doesNotAllocateTheLogicalRowsByColumnsMatrix() {
        assertThrows(java.util.concurrent.CancellationException.class,()->PCAModel.fitBatched(Integer.MAX_VALUE,8,2,32,
                i->{throw new java.util.concurrent.CancellationException("stop before reading the huge logical dataset");},n->{}));
    }
    @Test void clipsRankHandlesConstantInputAndPropagatesCancellation() {
        var p=PCAModel.fitBatched(3,2,10,2,i->new double[]{4,4},n->{});
        assertEquals(2,p.components().length);
        assertEquals(0,p.eigenvalues()[0]);
        assertTrue(Double.isNaN(p.varianceRatio()[0]));
        assertThrows(java.util.concurrent.CancellationException.class,()->PCAModel.fitBatched(3,2,1,1,i->new double[]{i,i},n->{throw new java.util.concurrent.CancellationException();}));
    }
}
