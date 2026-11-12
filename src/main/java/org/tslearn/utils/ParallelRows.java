package org.tslearn.utils;

import java.util.ArrayList;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.function.IntConsumer;

/** Scoped, bounded execution of independent rows. Each call waits for all rows. */
public final class ParallelRows implements AutoCloseable {
    private final int parallelism;
    private ExecutorService executor;

    public ParallelRows(int parallelism) {
        if (parallelism < 1) throw new IllegalArgumentException("parallelism must be positive");
        this.parallelism = parallelism;
    }

    public void forEach(int size, IntConsumer operation) {
        if (parallelism == 1 || size < 2) {
            for (int i = 0; i < size; i++) operation.accept(i);
            return;
        }
        if (executor == null) executor = Executors.newFixedThreadPool(parallelism);
        int chunks = (int) Math.min(size, 4L * parallelism);
        var tasks = new ArrayList<Callable<Void>>(chunks);
        for (int chunk = 0; chunk < chunks; chunk++) {
            int start = (int) ((long) size * chunk / chunks);
            int end = (int) ((long) size * (chunk + 1) / chunks);
            tasks.add(() -> {
                for (int i = start; i < end; i++) operation.accept(i);
                return null;
            });
        }
        try {
            // invokeAll completes every task before exposing a worker failure.
            for (var future : executor.invokeAll(tasks)) future.get();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("Parallel row computation interrupted", e);
        } catch (ExecutionException e) {
            if (e.getCause() instanceof RuntimeException cause) throw cause;
            if (e.getCause() instanceof Error cause) throw cause;
            throw new IllegalStateException("Parallel row computation failed", e.getCause());
        }
    }

    @Override public void close() {
        if (executor != null) executor.close();
    }
}
