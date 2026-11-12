package org.tslearn.decomposition;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class VariancePCATest {
    private final double[][] x={{3,1},{3,-1},{-3,1},{-3,-1}};
    @Test void selectsTheMinimalPrefixReachingVarianceForBothSolvers() {
        for(double target:new double[]{.85,.9,.95,1.0}) {
            var small=PCAModel.fitVariance(x,target);
            var batched=PCAModel.fitBatchedVariance(4,2,target,3,i->x[i],n->{});
            int count=target<=.9?1:2;
            assertEquals(count,small.components().length);assertEquals(count,batched.components().length);
            double retained=java.util.Arrays.stream(small.varianceRatio()).sum();
            assertTrue(retained+1e-12>=target);
            if(count>1)assertTrue(retained-small.varianceRatio()[count-1]<target);
            assertArrayEquals(small.eigenvalues(),batched.eigenvalues(),1e-10);
        }
    }
    @Test void constantClustersKeepOnePortableComponentWithUndefinedRatio() {
        var p=PCAModel.fitBatchedVariance(4,2,.95,2,i->new double[]{3,3},n->{});
        assertEquals(1,p.components().length);assertTrue(Double.isNaN(p.varianceRatio()[0]));
    }
    @Test void validatesTheTargetBeforeReadingInput() {
        for(double target:new double[]{0,-1,1.01,95,Double.NaN,Double.POSITIVE_INFINITY}) {
            assertThrows(IllegalArgumentException.class,()->PCAModel.fitVariance(x,target));
            assertThrows(IllegalArgumentException.class,()->PCAModel.fitBatchedVariance(4,2,target,2,i->{fail("Invalid target must not read data");return x[i];},n->{}));
        }
    }
}
