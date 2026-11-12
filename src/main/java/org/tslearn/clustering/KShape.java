package org.tslearn.clustering;

import org.apache.commons.math3.linear.Array2DRowRealMatrix;
import org.apache.commons.math3.linear.RealMatrix;
import org.apache.commons.math3.random.RandomGenerator;
import org.apache.commons.math3.random.Well19937c;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.tslearn.metrics.CrossCorrelation;
import org.tslearn.preprocessing.TimeSeriesScalerMeanVariance;
import org.tslearn.utils.EmptyClusterException;
import org.tslearn.utils.MatrixUtils;
import org.tslearn.utils.NativeLinearAlgebra;
import org.tslearn.utils.ParallelRows;

/**
 * KShape clustering for time series.
 * 
 * KShape was originally presented in:
 * J. Paparrizos & L. Gravano. k-Shape: Efficient and Accurate
 * Clustering of Time Series. SIGMOD 2015. pp. 1855-1870.
 * 
 * This implementation is equivalent to the Python tslearn KShape algorithm.
 */
public class KShape {
    
    private static final Logger logger = LoggerFactory.getLogger(KShape.class);
    
    // Parameters
    private final int nClusters;
    private final int parallelism;
    private final int maxIter;
    private final double tol;
    private final int nInit;
    private final boolean verbose;
    private final long randomState;
    private final Object init; // Can be "random" or RealMatrix[]
    
    // Fitted attributes
    private RealMatrix[] clusterCenters;
    private int[] labels;
    private double inertia;
    private int nIter;
    private boolean fitted = false;
    
    // Working variables
    private double[] norms;
    private double[] normsCentroids;
    public record FitProgress(String phase, boolean starting, long completed, long total, String unit,
                              int iteration, int maxIterations, int initialization, int cluster,
                              int members, double inertia) {}
    private int currentIteration;
    private int currentInitialization;
    private java.util.function.Consumer<FitProgress> metricsListener = event -> {};

    /** Structured fitting operations; totals describe individual operations, not time remaining.
     * Callbacks may execute on row workers; the consumer must be thread-safe.
     */
    public KShape setMetricsListener(java.util.function.Consumer<FitProgress> listener) {
        this.metricsListener = java.util.Objects.requireNonNull(listener);
        return this;
    }

    private void metric(String phase, boolean starting, long completed, long total,
                        String unit, int cluster, int members) {
        metricsListener.accept(new FitProgress(phase, starting, completed, total, unit,
                currentIteration, maxIter, currentInitialization, cluster, members, inertia));
    }

    private java.util.function.Consumer<String> progressListener = message -> {};

    /** Receive fitting milestones synchronously on the fitting thread.
     * Listener exceptions propagate, allowing cooperative cancellation between kernels.
     */
    public KShape setProgressListener(java.util.function.Consumer<String> listener) {
        this.progressListener = java.util.Objects.requireNonNull(listener);
        return this;
    }

    private void progress(String message) {
        progressListener.accept(message);
    }
    
    /**
     * Constructor with default parameters
     */
    public KShape() {
        this(3, 100, 1e-6, 1, false, 0L, "random");
    }
    
    /**
     * Full constructor
     * 
     * @param nClusters Number of clusters to form
     * @param maxIter Maximum number of iterations 
     * @param tol Inertia variation threshold for convergence
     * @param nInit Number of initialization attempts
     * @param verbose Whether to print progress information
     * @param randomState Random seed
     * @param init Initialization method ("random" or initial centroids)
     */
    public KShape(int nClusters, int maxIter, double tol, int nInit, 
                  boolean verbose, long randomState, Object init) {
        this(nClusters, maxIter, tol, nInit, verbose, randomState, init, 1);
    }

    /**
     * Full constructor with bounded parallel distance and alignment computation.
     * @param parallelism maximum number of row workers; 1 executes sequentially
     */
    public KShape(int nClusters, int maxIter, double tol, int nInit,
                  boolean verbose, long randomState, Object init, int parallelism) {
        if (parallelism < 1) throw new IllegalArgumentException("parallelism must be positive");
        this.parallelism = parallelism;
        this.nClusters = nClusters;
        this.maxIter = maxIter;
        this.tol = tol;
        this.nInit = nInit;
        this.verbose = verbose;
        this.randomState = randomState;
        this.init = init;
    }
    
    /**
     * Check if the model has been fitted
     */
    public boolean isFitted() {
        return fitted;
    }
    
    /**
     * Shape extraction step - finds optimal centroid for cluster k
     */
    private RealMatrix shapeExtraction(RealMatrix[] X, int k, ParallelRows rows) {
        int sz = X[0].getRowDimension();
        
        // Extract data for cluster k
        RealMatrix[] clusterData = MatrixUtils.extractClusterData(X, labels, k);
        double[] clusterNorms = MatrixUtils.extractClusterNorms(norms, labels, k);
        
        if (clusterData.length == 0) {
            throw new EmptyClusterException("Cluster " + k + " is empty");
        }
        
        metric("centroid_alignment", true, 0, clusterData.length, "series", k + 1, clusterData.length);
        // Compute y-shifted SBD vectors
        RealMatrix[] Xp = CrossCorrelation.yShiftedSbdVec(
            clusterCenters[k], 
            clusterData, 
            -1, // norm_ref = -1 (auto-compute)
            clusterNorms, rows,
            done -> metric("centroid_alignment", false, done, clusterData.length, "series", k + 1, clusterData.length)
        );
        
        metric("centroid_alignment", false, clusterData.length, clusterData.length, "series", k + 1, clusterData.length);
        metric("centroid_decomposition", true, 0, 1, "kernels", k + 1, clusterData.length);
        // Xp Q centres each aligned series. (Xp Q)^T (Xp Q) equals
        // Q^T Xp^T Xp Q, without building Q or three dense matrix products.
        double[] centred = new double[Math.multiplyExact(clusterData.length, sz)];
        for (int i = 0; i < clusterData.length; i++) {
            double[] row = MatrixUtils.matrixToArray(Xp[i]);
            double mean = 0.0;
            for (double value : row) mean += value;
            mean /= sz;
            for (int j = 0; j < sz; j++) centred[i * sz + j] = row[j] - mean;
        }
        double[] eigenvector;
        if (clusterData.length < sz) {
            eigenvector = NativeLinearAlgebra.rightSingularSystem(centred, clusterData.length, sz, 1).vectors()[0];
        } else {
            double[] covariance = NativeLinearAlgebra.gram(centred, clusterData.length, sz);
            eigenvector = NativeLinearAlgebra.leadingEigenvectors(covariance, sz, 1)[0];
        }
        RealMatrix muK = MatrixUtils.arrayToMatrix(eigenvector);
        metric("centroid_decomposition", false, 1, 1, "kernels", k + 1, clusterData.length);
        metric("centroid_sign", true, 0, clusterData.length, "series", k + 1, clusterData.length);

        // Choose sign based on distance minimization
        double distPlusMu = 0.0;
        double distMinusMu = 0.0;
        
        RealMatrix negativeMu = muK.scalarMultiply(-1);
        for (int i = 0; i < clusterData.length; i++) {
            RealMatrix xi = Xp[i];
            distPlusMu += computeEuclideanDistance(xi, muK);
            distMinusMu += computeEuclideanDistance(xi, negativeMu);
        }
        
        if (distMinusMu < distPlusMu) {
            muK = muK.scalarMultiply(-1);
        }
        
        metric("centroid_sign", false, clusterData.length, clusterData.length, "series", k + 1, clusterData.length);
        return muK;
    }
    
    /**
     * Compute simple centroid (mean) as fallback when eigendecomposition fails
     */
    private RealMatrix computeSimpleCentroid(RealMatrix[] clusterData) {
        if (clusterData.length == 0) {
            throw new EmptyClusterException("Cannot compute centroid for empty cluster");
        }
        
        int sz = clusterData[0].getRowDimension();
        int d = clusterData[0].getColumnDimension();
        
        RealMatrix centroid = new Array2DRowRealMatrix(sz, d);
        
        // Compute mean across all series in cluster
        for (int i = 0; i < sz; i++) {
            for (int j = 0; j < d; j++) {
                double sum = 0.0;
                for (RealMatrix ts : clusterData) {
                    sum += ts.getEntry(i, j);
                }
                centroid.setEntry(i, j, sum / clusterData.length);
            }
        }
        
        return centroid;
    }
    
    /**
     * Compute Euclidean distance between two matrices
     */
    private double computeEuclideanDistance(RealMatrix a, RealMatrix b) {
        RealMatrix diff = a.subtract(b);
        double sum = 0.0;
        for (int i = 0; i < diff.getRowDimension(); i++) {
            for (int j = 0; j < diff.getColumnDimension(); j++) {
                double val = diff.getEntry(i, j);
                sum += val * val;
            }
        }
        return Math.sqrt(sum);
    }
    
    /**
     * Update all centroids
     */
    private void updateCentroids(RealMatrix[] X, ParallelRows rows) {
        for (int k = 0; k < nClusters; k++) {
            progress("Centroid " + (k + 1) + "/" + nClusters + ": shape extraction started");
            RealMatrix newCentroid = shapeExtraction(X, k, rows);
            clusterCenters[k] = newCentroid;
            progress("Centroid " + (k + 1) + "/" + nClusters + ": shape extraction completed");
        }
        
        // Normalize centroids
        clusterCenters = new TimeSeriesScalerMeanVariance().fitTransform(clusterCenters);
        
        // Update centroid norms
        normsCentroids = MatrixUtils.computeNorms(clusterCenters);
    }
    
    /**
     * Compute cross-distances between data and centroids
     */
    private double[][] crossDists(RealMatrix[] X, ParallelRows rows) {
        double[][] ccDists = CrossCorrelation.cdistNormalizedCC(
            X, clusterCenters, norms, normsCentroids, false, rows,
            done -> metric("assignment", false, done, X.length, "series", 0, X.length));
        
        // Convert to distance (1 - correlation)
        for (int i = 0; i < ccDists.length; i++) {
            for (int j = 0; j < ccDists[i].length; j++) {
                ccDists[i][j] = 1.0 - ccDists[i][j];
            }
        }
        
        return ccDists;
    }
    
    /**
     * Assign samples to closest centroids
     */
    private void assign(RealMatrix[] X, ParallelRows rows) {
        metric("assignment", true, 0, X.length, "series", 0, X.length);
        progress("Assigning " + X.length + " series to " + nClusters + " clusters");
        double[][] dists = crossDists(X, rows);
        
        // Find closest centroid for each sample
        labels = new int[X.length];
        for (int i = 0; i < labels.length; i++) {
            labels[i] = MatrixUtils.argMin(dists[i]);
        }
        
        // Check for empty clusters
        MatrixUtils.checkNoEmptyCluster(labels, nClusters);
        
        // Compute inertia
        inertia = MatrixUtils.computeInertia(dists, labels);
        metric("assignment", false, X.length, X.length, "series", 0, X.length);
        progress("Assignment completed; inertia=" + inertia);
    }
    
    /**
     * Fit one initialization
     */
    private void fitOneInit(RealMatrix[] X, long seed, ParallelRows rows) {
        RandomGenerator rng = new Well19937c(seed);
        
        // Initialize centroids
        if (init instanceof RealMatrix[]) {
            clusterCenters = new RealMatrix[nClusters];
            RealMatrix[] initCenters = (RealMatrix[]) init;
            for (int i = 0; i < nClusters; i++) {
                clusterCenters[i] = MatrixUtils.copy(initCenters[i]);
            }
        } else if ("random".equals(init)) {
            int[] indices = MatrixUtils.randomChoice(X.length, nClusters, seed);
            clusterCenters = new RealMatrix[nClusters];
            for (int i = 0; i < nClusters; i++) {
                clusterCenters[i] = MatrixUtils.copy(X[indices[i]]);
            }
        } else {
            throw new IllegalArgumentException("Invalid init parameter: " + init);
        }
        
        normsCentroids = MatrixUtils.computeNorms(clusterCenters);
        assign(X, rows);
        
        double oldInertia = Double.POSITIVE_INFINITY;
        
        for (int iter = 0; iter < maxIter; iter++) {
            currentIteration = iter + 1;
            progress("Iteration " + (iter + 1) + "/" + maxIter + " started");
            RealMatrix[] oldClusterCenters = new RealMatrix[nClusters];
            for (int i = 0; i < nClusters; i++) {
                oldClusterCenters[i] = MatrixUtils.copy(clusterCenters[i]);
            }
            
            updateCentroids(X, rows);
            assign(X, rows);
            
            if (verbose) {
                System.out.printf("%.3f --> ", inertia);
            }
            
            progress("Iteration " + (iter + 1) + "/" + maxIter + " completed; inertia=" + inertia);
            if (Math.abs(oldInertia - inertia) < tol || (oldInertia - inertia) < 0) {
                progress("Stopping after iteration " + (iter + 1) + ": "
                        + (inertia > oldInertia ? "inertia increased" : "converged")
                        + "; restoring previous centroids");
                clusterCenters = oldClusterCenters;
                assign(X, rows);
                break;
            }
            
            oldInertia = inertia;
            nIter = iter + 1;
        }
        
        if (verbose) {
            System.out.println();
        }
    }
    
    /**
     * Fit the KShape model
     * 
     * @param X Time series dataset 
     * @return This fitted estimator
     */
    public KShape fit(RealMatrix[] X) {
        try (var rows = new ParallelRows(parallelism)) {
            return fit(X, rows);
        }
    }

    private KShape fit(RealMatrix[] X, ParallelRows rows) {
        if (X == null || X.length == 0) {
            throw new IllegalArgumentException("Input cannot be null or empty");
        }
        
        // Verify all time series have same dimensions
        int sz = X[0].getRowDimension();
        int d = X[0].getColumnDimension();
        for (RealMatrix ts : X) {
            if (ts.getRowDimension() != sz || ts.getColumnDimension() != d) {
                throw new IllegalArgumentException("All time series must have same dimensions");
            }
        }
        
        currentIteration = 0; currentInitialization = 0;
        metric("norms", true, 0, X.length, "series", 0, X.length);
        progress("Computing norms for " + X.length + " series of length " + sz);
        norms = MatrixUtils.computeNorms(X);
        metric("norms", false, X.length, X.length, "series", 0, X.length);
        
        fitted = false;
        int maxAttempts = init instanceof RealMatrix[] ? 1 : Math.max(nInit, 10);
        
        labels = null;
        inertia = Double.POSITIVE_INFINITY;
        clusterCenters = null;
        nIter = 0;
        
        RealMatrix[] bestCentroids = null;
        double minInertia = Double.POSITIVE_INFINITY;
        int nSuccessful = 0;
        int nAttempts = 0;
        
        while (nSuccessful < nInit && nAttempts < maxAttempts) {
            try {
                if (verbose && nInit > 1) {
                    System.out.println("Init " + (nSuccessful + 1));
                }
                nAttempts++;
                currentInitialization = nAttempts; currentIteration = 0;
                progress("Initialization " + nAttempts + "/" + maxAttempts + " started");
                fitOneInit(X, randomState + nAttempts, rows);
                
                if (inertia < minInertia) {
                    bestCentroids = new RealMatrix[nClusters];
                    for (int i = 0; i < nClusters; i++) {
                        bestCentroids[i] = MatrixUtils.copy(clusterCenters[i]);
                    }
                    minInertia = inertia;
                }
                nSuccessful++;
                
            } catch (EmptyClusterException e) {
                progress("Initialization " + nAttempts + " rejected: " + e.getMessage());
                if (verbose) {
                    System.out.println("Resumed because of empty cluster");
                }
            }
        }
        
        if (bestCentroids == null) {
            throw new EmptyClusterException("No initialization produced all requested clusters");
        }
        if (bestCentroids != null) {
            clusterCenters = bestCentroids;
            inertia = minInertia;
            normsCentroids = MatrixUtils.computeNorms(clusterCenters);
            assign(X, rows);
        }
        
        fitted = true;
        progress("Fit completed; inertia=" + inertia);
        return this;
    }
    
    /**
     * Fit the model and predict cluster labels
     */
    public int[] fitPredict(RealMatrix[] X) {
        return fit(X).getLabels();
    }
    
    /**
     * Predict cluster labels for new data
     */
    public int[] predict(RealMatrix[] X) {
        try (var rows = new ParallelRows(parallelism)) {
            return predict(X, rows);
        }
    }

    private int[] predict(RealMatrix[] X, ParallelRows rows) {
        if (!fitted) {
            throw new IllegalStateException("Model must be fitted before prediction");
        }
        
        if (X == null || X.length == 0) {
            throw new IllegalArgumentException("Input cannot be null or empty");
        }
        
        // Verify dimensions compatibility
        int sz = clusterCenters[0].getRowDimension();
        int d = clusterCenters[0].getColumnDimension();
        for (RealMatrix ts : X) {
            if (ts.getRowDimension() != sz || ts.getColumnDimension() != d) {
                throw new IllegalArgumentException("Input dimensions must match fitted data");
            }
        }
        
        // Normalize input data
        RealMatrix[] XNormalized = new TimeSeriesScalerMeanVariance().fitTransform(X);
        double[] inputNorms = MatrixUtils.computeNorms(XNormalized);
        
        // Compute distances
        double[][] dists = CrossCorrelation.cdistNormalizedCC(
            XNormalized, clusterCenters, inputNorms, normsCentroids, false, rows);
        
        // Convert to distances (1 - correlation)
        for (int i = 0; i < dists.length; i++) {
            for (int j = 0; j < dists[i].length; j++) {
                dists[i][j] = 1.0 - dists[i][j];
            }
        }
        
        // Assign to closest centroids
        int[] predictedLabels = new int[X.length];
        for (int i = 0; i < predictedLabels.length; i++) {
            predictedLabels[i] = MatrixUtils.argMin(dists[i]);
        }
        
        return predictedLabels;
    }
    
    /**
     * Convenience method to fit with double array input
     */
    public KShape fit(double[][][] X) {
        return fit(MatrixUtils.toTimeSeriesDataset(X));
    }
    
    /**
     * Convenience method to fit with 2D double array input (univariate)
     */
    public KShape fit(double[][] X) {
        return fit(MatrixUtils.toTimeSeriesDataset(X));
    }
    
    /**
     * Convenience method to predict with double array input
     */
    public int[] predict(double[][][] X) {
        return predict(MatrixUtils.toTimeSeriesDataset(X));
    }
    
    /**
     * Convenience method to predict with 2D double array input (univariate)
     */
    public int[] predict(double[][] X) {
        return predict(MatrixUtils.toTimeSeriesDataset(X));
    }
    
    // Getters
    public RealMatrix[] getClusterCenters() { return clusterCenters; }
    public int[] getLabels() { return labels; }
    public double getInertia() { return inertia; }
    public int getNIter() { return nIter; }
    public int getParallelism() { return parallelism; }
    public int getNClusters() { return nClusters; }
    public int getMaxIter() { return maxIter; }
    public double getTol() { return tol; }
    public int getNInit() { return nInit; }
    public boolean isVerbose() { return verbose; }
    public long getRandomState() { return randomState; }
}
