package org.tslearn.utils;

import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicIntegerArray;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class ParallelRowsTest {
    @Test void executesConcurrentlyWithinWorkerLimitAndVisitsEachRowOnce() {
        var barrier = new CyclicBarrier(2);
        Set<Thread> threads = ConcurrentHashMap.newKeySet();
        var visits = new AtomicIntegerArray(2);
        try (var rows = new ParallelRows(2)) {
            rows.forEach(2, i -> {
                threads.add(Thread.currentThread());
                visits.incrementAndGet(i);
                try { barrier.await(5, TimeUnit.SECONDS); }
                catch (Exception e) { throw new IllegalStateException(e); }
            });
            assertEquals(2, threads.size());
            for (int i = 0; i < 2; i++) assertEquals(1, visits.get(i));
            rows.forEach(100, i -> threads.add(Thread.currentThread()));
            assertEquals(2, threads.size());
        }
    }

    @Test void sequentialModeRunsOnCallerAndWorkerFailuresArePropagated() {
        Thread caller = Thread.currentThread();
        try (var rows = new ParallelRows(1)) {
            rows.forEach(10, i -> assertSame(caller, Thread.currentThread()));
        }
        var failure = new IllegalArgumentException("worker failure");
        try (var rows = new ParallelRows(2)) {
            assertSame(failure, assertThrows(IllegalArgumentException.class,
                    () -> rows.forEach(10, i -> { if (i == 0) throw failure; })));
            var visits = new AtomicIntegerArray(17);
            rows.forEach(17, i -> visits.incrementAndGet(i));
            for (int i = 0; i < 17; i++) assertEquals(1, visits.get(i));
        }
    }
}
