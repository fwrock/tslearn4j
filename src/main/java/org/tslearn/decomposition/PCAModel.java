package org.tslearn.decomposition;

import org.tslearn.utils.NativeLinearAlgebra;
import org.tslearn.preprocessing.TimeSeriesResampler;

/** Portable double-precision PCA; no framework objects or Python pickle required. */
public record PCAModel(double[] mean,double[][] components,double[] eigenvalues,double[] varianceRatio,int size) {
    public static PCAModel fit(double[][] data,int count) { return fitAbout(data,count,null); }
    /** Experimental fixed-origin decomposition: do not re-centre residuals around their mean. */
    public static PCAModel fitAbout(double[][] data,int count,double[] origin) {
        if(data.length==0 || data[0].length==0 || count<1)throw new IllegalArgumentException("Invalid PCA dataset");
        int n=data.length,t=data[0].length,k=Math.min(count,Math.min(n,t));double[] mean=new double[t];
        for(double[] row:data) {if(row.length!=t)throw new IllegalArgumentException("Ragged PCA dataset");for(int j=0;j<t;j++)mean[j]+=row[j]/n;}
        if(origin!=null)mean=checkedOrigin(origin,t);
        double[] centred=new double[Math.multiplyExact(n,t)];
        for(int i=0;i<n;i++)for(int j=0;j<t;j++)centred[i*t+j]=data[i][j]-mean[j];
        double total=0;for(double value:centred)total+=value*value;
        var eig=NativeLinearAlgebra.rightSingularSystem(centred,n,t,k);double[] ratio=new double[k],values=new double[k];
        for(int j=0;j<k;j++) {values[j]=Math.max(0,eig.values()[j])/Math.max(1,n-1);ratio[j]=total>0?Math.max(0,eig.values()[j])/total:Double.NaN;}
        return new PCAModel(mean,eig.vectors(),values,ratio,n);
    }
    /** Exact covariance PCA for tall datasets. Memory is O(columns^2 + batch*columns),
     * never rows*columns. Progress spans the mean and covariance passes (2*rows).
     * Covariance eigendecomposition can differ numerically from SVD near zero eigenvalues.
     */
    public static PCAModel fitBatched(int rows,int columns,int count,int batchSize,
            java.util.function.IntFunction<double[]> readRow,java.util.function.LongConsumer progress) {
        return fitBatchedAbout(rows,columns,count,batchSize,readRow,progress,null);
    }
    public static PCAModel fitBatchedAbout(int rows,int columns,int count,int batchSize,
            java.util.function.IntFunction<double[]> readRow,java.util.function.LongConsumer progress,double[] origin) {
        if(rows<1 || columns<1 || count<1 || batchSize<1)throw new IllegalArgumentException("Invalid batched PCA shape");
        int k=Math.min(count,Math.min(rows,columns));double[] mean=new double[columns];
        for(int i=0;i<rows;i++) {
            double[] row=readRow.apply(i);
            if(row.length!=columns)throw new IllegalArgumentException("Ragged PCA dataset");
            for(int j=0;j<columns;j++)mean[j]+=row[j]/rows;
            if((i+1)%batchSize==0 || i+1==rows)progress.accept(i+1L);
        }
        if(origin!=null)mean=checkedOrigin(origin,columns);
        double[] covariance=new double[Math.multiplyExact(columns,columns)];
        int capacity=Math.min(rows,batchSize);double[] batch=new double[Math.multiplyExact(capacity,columns)];
        for(int start=0;start<rows;start+=capacity) {
            int n=Math.min(capacity,rows-start);
            if(n!=capacity)batch=new double[Math.multiplyExact(n,columns)];
            for(int i=0;i<n;i++) {
                double[] row=readRow.apply(start+i);
                if(row.length!=columns)throw new IllegalArgumentException("Ragged PCA dataset");
                for(int j=0;j<columns;j++)batch[i*columns+j]=row[j]-mean[j];
            }
            NativeLinearAlgebra.addGram(batch,n,columns,covariance);
            progress.accept(rows+(long)start+n);
        }
        double total=0;for(int j=0;j<columns;j++)total+=covariance[j*columns+j];
        var eig=NativeLinearAlgebra.eigenSystem(covariance,columns,k);
        double[] values=new double[k],ratio=new double[k];
        for(int component=0;component<k;component++) {
            values[component]=Math.max(0,eig.values()[component])/Math.max(1,rows-1);
            ratio[component]=total>0?Math.max(0,eig.values()[component])/total:Double.NaN;
            double[] v=eig.vectors()[component];int largest=0;
            for(int j=1;j<columns;j++)if(Math.abs(v[j])>Math.abs(v[largest]))largest=j;
            if(v[largest]<0)for(int j=0;j<columns;j++)v[j]=-v[j];
        }
        return new PCAModel(mean,eig.vectors(),values,ratio,rows);
    }
    /** Select the smallest spectral prefix reaching the requested variance fraction. */
    private static PCAModel retainVariance(PCAModel full,double target) {
        if(!Double.isFinite(target) || target<=0 || target>1)throw new IllegalArgumentException("PCA variance target must be in (0,1]");
        double total=0;for(double value:full.eigenvalues)total+=Math.max(0,value);
        int count=1;
        if(total>0) {
            double retained=0;count=0;
            do {retained+=Math.max(0,full.eigenvalues[count]);count++;}
            while(count<full.eigenvalues.length && retained<target*total);
        }
        return new PCAModel(full.mean,java.util.Arrays.copyOf(full.components,count),
                java.util.Arrays.copyOf(full.eigenvalues,count),java.util.Arrays.copyOf(full.varianceRatio,count),full.size);
    }
    public static PCAModel fitVariance(double[][] data,double target) {
        if(!Double.isFinite(target) || target<=0 || target>1)throw new IllegalArgumentException("PCA variance target must be in (0,1]");
        if(data.length==0 || data[0].length==0)throw new IllegalArgumentException("Invalid PCA dataset");
        return retainVariance(fit(data,Math.min(data.length,data[0].length)),target);
    }
    public static PCAModel fitBatchedVariance(int rows,int columns,double target,int batchSize,
            java.util.function.IntFunction<double[]> readRow,java.util.function.LongConsumer progress) {
        if(!Double.isFinite(target) || target<=0 || target>1)throw new IllegalArgumentException("PCA variance target must be in (0,1]");
        return retainVariance(fitBatched(rows,columns,Math.min(rows,columns),batchSize,readRow,progress),target);
    }
    private static double[] checkedOrigin(double[] origin,int columns) {
        if(origin.length!=columns)throw new IllegalArgumentException("PCA origin length mismatch");
        for(double value:origin)if(!Double.isFinite(value))throw new IllegalArgumentException("PCA origin must be finite");
        return origin.clone();
    }
    public static PCAModel fitAboutVariance(double[][] data,double target,double[] origin) {
        if(!Double.isFinite(target) || target<=0 || target>1)throw new IllegalArgumentException("PCA variance target must be in (0,1]");
        if(data.length==0 || data[0].length==0)throw new IllegalArgumentException("Invalid PCA dataset");
        return retainVariance(fitAbout(data,Math.min(data.length,data[0].length),origin),target);
    }
    public static PCAModel fitBatchedAboutVariance(int rows,int columns,double target,int batchSize,
            java.util.function.IntFunction<double[]> readRow,java.util.function.LongConsumer progress,double[] origin) {
        if(!Double.isFinite(target) || target<=0 || target>1)throw new IllegalArgumentException("PCA variance target must be in (0,1]");
        return retainVariance(fitBatchedAbout(rows,columns,Math.min(rows,columns),batchSize,readRow,progress,origin),target);
    }
    public double[] weights(double[] observed,boolean stretch,String interpolation) {
        double[] x=stretch?TimeSeriesResampler.resample(observed,mean.length,interpolation):observed;
        if(x.length>mean.length)throw new IllegalArgumentException("Observation exceeds trained horizon");
        double[] centred=new double[x.length];for(int i=0;i<x.length;i++)centred[i]=x[i]-mean[i];
        if(stretch) {
            double[] result=new double[components.length];
            for(int k=0;k<result.length;k++)for(int j=0;j<x.length;j++)result[k]+=components[k][j]*centred[j];
            return result;
        }
        double[][] design=new double[x.length][components.length];
        for(int j=0;j<x.length;j++)for(int k=0;k<components.length;k++)design[j][k]=components[k][j];
        return NativeLinearAlgebra.leastSquares(design,centred);
    }
    public double[] project(double[] x) {
        if(x.length!=mean.length)throw new IllegalArgumentException("Projection length mismatch");
        double[] out=new double[components.length];
        for(int k=0;k<out.length;k++)for(int j=0;j<x.length;j++)out[k]+=components[k][j]*(x[j]-mean[j]);
        return out;
    }
    public double[] filter(double[] weights) {
        double[] out=weights.clone();double noise=eigenvalues[eigenvalues.length-1];
        for(int i=0;i<out.length;i++)out[i]*=eigenvalues[i]/(eigenvalues[i]+noise);
        return out;
    }
    public double[] reconstruct(double[] weights,int length) {
        double[] out=new double[length];
        for(int j=0;j<length;j++) {
            out[j]=mean[Math.min(j,mean.length-1)];
            if(j<mean.length)for(int k=0;k<weights.length;k++)out[j]+=components[k][j]*weights[k];
        }
        return out;
    }
}
