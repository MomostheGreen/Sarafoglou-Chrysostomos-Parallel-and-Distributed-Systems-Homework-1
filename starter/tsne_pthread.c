#include "data.h"
#include <assert.h>
#include <float.h>
#include <math.h>
#include <matio.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define MAX_TREE_DEPTH 50

typedef struct {
  double xCell, yCell;
  double side;
  double xCentreMass, yCentreMass;
  int64_t mass;
  int32_t child[4];
  int32_t leafHead;
  int32_t leafCounter;
} quadTreeNode;

typedef struct {
  quadTreeNode *nodes;
  int32_t *nextPoint;
  int32_t numberOfCells;
  int32_t capacityOfCells;
  int32_t leafCapacity;
} quadTree;

/* Reusable persistent thread pool with atomic dynamic work-queue dispatch */
typedef void (*rangeFunction)(int threadId, int64_t startIndex, int64_t endIndex, void *rawArg);

typedef struct threadPool threadPool;

typedef struct {
  int threadId;
  threadPool *pool;
} workerArgument;

struct threadPool {
  pthread_t *threads;
  workerArgument *workerArgs;
  int numThreads;

  pthread_mutex_t mutex;
  pthread_cond_t startCond;
  pthread_cond_t doneCond;
  int jobGeneration;
  int activeWorkers;
  int shutdown;

  atomic_int_fast64_t nextIndex;
  int64_t n;
  int64_t chunkSize;
  rangeFunction func;
  void *arg;
};

static void *poolWorkerLoop(void *rawArg) {
  workerArgument *workerArg = (workerArgument *)rawArg;
  threadPool *pool = workerArg->pool;
  int lastGeneration = 0;

  while (1) {
    pthread_mutex_lock(&pool->mutex);
    while (!pool->shutdown && pool->jobGeneration == lastGeneration) {
      pthread_cond_wait(&pool->startCond, &pool->mutex);
    }
    if (pool->shutdown) {
      pthread_mutex_unlock(&pool->mutex);
      break;
    }
    lastGeneration = pool->jobGeneration;
    int64_t n = pool->n;
    int64_t chunkSize = pool->chunkSize;
    rangeFunction func = pool->func;
    void *arg = pool->arg;
    pthread_mutex_unlock(&pool->mutex);

    while (1) {
      int64_t startIndex = atomic_fetch_add_explicit(&pool->nextIndex, chunkSize, memory_order_relaxed);
      if (startIndex >= n) break;
      int64_t endIndex = startIndex + chunkSize;
      if (endIndex > n) endIndex = n;
      func(workerArg->threadId, startIndex, endIndex, arg);
    }

    pthread_mutex_lock(&pool->mutex);
    pool->activeWorkers--;
    if (pool->activeWorkers == 0) {
      pthread_cond_signal(&pool->doneCond);
    }
    pthread_mutex_unlock(&pool->mutex);
  }
  return NULL;
}

static void createThreadPool(threadPool *pool, int numThreads) {
  memset(pool, 0, sizeof(*pool));
  pool->numThreads = (numThreads > 0) ? numThreads : 1;
  if (pool->numThreads <= 1) return;

  pthread_mutex_init(&pool->mutex, NULL);
  pthread_cond_init(&pool->startCond, NULL);
  pthread_cond_init(&pool->doneCond, NULL);

  pool->threads = malloc((size_t)pool->numThreads * sizeof(pthread_t));
  pool->workerArgs = malloc((size_t)pool->numThreads * sizeof(workerArgument));
  if (!pool->threads || !pool->workerArgs) { perror("malloc threadPool"); exit(1); }

  for (int threadIdx = 0; threadIdx < pool->numThreads; threadIdx++) {
    pool->workerArgs[threadIdx].threadId = threadIdx;
    pool->workerArgs[threadIdx].pool = pool;
    pthread_create(&pool->threads[threadIdx], NULL, poolWorkerLoop, &pool->workerArgs[threadIdx]);
  }
}

static void destroyThreadPool(threadPool *pool) {
  if (!pool || pool->numThreads <= 1) return;
  pthread_mutex_lock(&pool->mutex);
  pool->shutdown = 1;
  pthread_cond_broadcast(&pool->startCond);
  pthread_mutex_unlock(&pool->mutex);

  for (int threadIdx = 0; threadIdx < pool->numThreads; threadIdx++) {
    pthread_join(pool->threads[threadIdx], NULL);
  }
  pthread_mutex_destroy(&pool->mutex);
  pthread_cond_destroy(&pool->startCond);
  pthread_cond_destroy(&pool->doneCond);
  free(pool->threads);
  free(pool->workerArgs);
}

static void parallelFor(threadPool *pool, int64_t n, int64_t chunkSize, rangeFunction func, void *arg) {
  if (n <= 0) return;
  if (!pool || pool->numThreads <= 1) {
    func(0, 0, n, arg);
    return;
  }

  pthread_mutex_lock(&pool->mutex);
  atomic_init(&pool->nextIndex, 0);
  pool->n = n;
  pool->chunkSize = chunkSize;
  pool->func = func;
  pool->arg = arg;
  pool->activeWorkers = pool->numThreads;
  pool->jobGeneration++;
  pthread_cond_broadcast(&pool->startCond);
  while (pool->activeWorkers > 0) {
    pthread_cond_wait(&pool->doneCond, &pool->mutex);
  }
  pthread_mutex_unlock(&pool->mutex);
}

static double giveTime(void) {
  struct timespec currentTime;
  clock_gettime(CLOCK_MONOTONIC, &currentTime);
  return (double)currentTime.tv_sec + 1e-9 * (double)currentTime.tv_nsec;
}

static int64_t findEdge(const graph_t *edgeGraph, int64_t columnIndex, int64_t targetRow) {
  int64_t lowerArrayBound = edgeGraph->colptr[columnIndex];
  int64_t highArrayBound = edgeGraph->colptr[columnIndex + 1] - 1;
  while (lowerArrayBound <= highArrayBound) {
    int64_t middleArrayIndex = lowerArrayBound + ((highArrayBound - lowerArrayBound) >> 1);
    int64_t currentRow = edgeGraph->row[middleArrayIndex];
    if (currentRow == targetRow) return middleArrayIndex;
    if (currentRow < targetRow) lowerArrayBound = middleArrayIndex + 1;
    else highArrayBound = middleArrayIndex - 1;
  }
  for (int64_t k = edgeGraph->colptr[columnIndex]; k < edgeGraph->colptr[columnIndex + 1]; k++) {
    if (edgeGraph->row[k] == targetRow) return k;
  }
  return -1;
}

static double evaluateEntropy(const double *normalisedWeight, int64_t currentDegree, double beta, double *probabilityBuffer) {
  double sum = 0.0;
  for (int64_t idx = 0; idx < currentDegree; idx++) {
    probabilityBuffer[idx] = pow(normalisedWeight[idx], beta);
    sum += probabilityBuffer[idx];
  }
  double inverseSum = 1.0 / sum;
  double H = 0.0;
  for (int64_t idx = 0; idx < currentDegree; idx++) {
    double p = probabilityBuffer[idx] * inverseSum;
    probabilityBuffer[idx] = p;
    if (p > 0.0) H -= p * log(p);
  }
  return H;
}

/* Phase 1 workers */
typedef struct {
  const graph_t *graph;
  double perplexity;
  double *beta;
  double *conditionalProbabilities;
  double *jointProbabilities;
} phase1Argument;

static void bisectionWorker(int threadId, int64_t startIndex, int64_t endIndex, void *rawArg) {
  (void)threadId;
  phase1Argument *arg = (phase1Argument *)rawArg;
  const graph_t *graph = arg->graph;
  double perplexity = arg->perplexity;

  for (int64_t i = startIndex; i < endIndex; i++) {
    int64_t columnStart = graph->colptr[i];
    int64_t currentDegree = graph->colptr[i + 1] - columnStart;
    if (currentDegree <= 0) {
      arg->beta[i] = 0.0;
      continue;
    }

    double minWeight = graph->val[columnStart], maxWeight = graph->val[columnStart];
    for (int64_t idx = 1; idx < currentDegree; idx++) {
      double edgeWeight = graph->val[columnStart + idx];
      if (edgeWeight < minWeight) minWeight = edgeWeight;
      if (edgeWeight > maxWeight) maxWeight = edgeWeight;
    }

    if (currentDegree == 1 || perplexity >= (double)currentDegree || (maxWeight - minWeight) <= 1e-15 * maxWeight) {
      arg->beta[i] = 0.0;
      double inverseDegree = 1.0 / (double)currentDegree;
      for (int64_t idx = 0; idx < currentDegree; idx++) arg->conditionalProbabilities[columnStart + idx] = inverseDegree;
      continue;
    }

    double stackWeight[256], stackProb[256];
    double *normalisedWeight = (currentDegree <= 256) ? stackWeight : malloc((size_t)currentDegree * sizeof(double));
    double *probabilityBuffer = (currentDegree <= 256) ? stackProb : malloc((size_t)currentDegree * sizeof(double));

    double inverseMaxWeight = 1.0 / maxWeight;
    for (int64_t idx = 0; idx < currentDegree; idx++) {
      normalisedWeight[idx] = graph->val[columnStart + idx] * inverseMaxWeight;
    }

    double targetEntropy = log(fmin(perplexity, (double)currentDegree));
    double lowerBetaBound = 0.0, highBetaBound = 1.0;
    while (evaluateEntropy(normalisedWeight, currentDegree, highBetaBound, probabilityBuffer) > targetEntropy && highBetaBound < 1e12) {
      lowerBetaBound = highBetaBound;
      highBetaBound *= 2.0;
    }

    double middleBeta = 0.0;
    for (int iter = 0; iter < 100; iter++) {
      middleBeta = 0.5 * (lowerBetaBound + highBetaBound);
      double H = evaluateEntropy(normalisedWeight, currentDegree, middleBeta, probabilityBuffer);
      if (fabs(H - targetEntropy) < 1e-7) break;
      if (H > targetEntropy) lowerBetaBound = middleBeta;
      else highBetaBound = middleBeta;
    }

    arg->beta[i] = middleBeta;
    for (int64_t idx = 0; idx < currentDegree; idx++) {
      arg->conditionalProbabilities[columnStart + idx] = probabilityBuffer[idx];
    }

    if (currentDegree > 256) {
      free(normalisedWeight);
      free(probabilityBuffer);
    }
  }
}

static void symmetrizeWorker(int threadId, int64_t startIndex, int64_t endIndex, void *rawArg) {
  (void)threadId;
  phase1Argument *arg = (phase1Argument *)rawArg;
  const graph_t *graph = arg->graph;
  double normalFactor = 1.0 / (2.0 * (double)graph->n);

  for (int64_t i = startIndex; i < endIndex; i++) {
    for (int64_t k = graph->colptr[i]; k < graph->colptr[i + 1]; k++) {
      int64_t j = graph->row[k];
      int64_t reverseK = findEdge(graph, j, i);
      double reverseProb = (reverseK >= 0) ? arg->conditionalProbabilities[reverseK] : 0.0;
      arg->jointProbabilities[k] = (arg->conditionalProbabilities[k] + reverseProb) * normalFactor;
    }
  }
}

static void computeProbability(threadPool *pool, const graph_t *probabilityGraph, double perplexity, double *beta, double *jointProbabilities) {
  double *conditionalProbabilities = malloc((size_t)probabilityGraph->nnz * sizeof(double));
  if (!conditionalProbabilities) { perror("malloc conditionalProbabilities"); exit(1); }

  phase1Argument arg = {probabilityGraph, perplexity, beta, conditionalProbabilities, jointProbabilities};
  parallelFor(pool, probabilityGraph->n, 64, bisectionWorker, &arg);
  parallelFor(pool, probabilityGraph->n, 64, symmetrizeWorker, &arg);

  free(conditionalProbabilities);
}

/* Phase 2 worker */
typedef struct {
  const graph_t *graph;
  const double *jointProbabilities;
  const double *Y;
  double *attractiveForces;
} attractiveForceArgument;

static void attractiveForceWorker(int threadId, int64_t startIndex, int64_t endIndex, void *rawArg) {
  (void)threadId;
  attractiveForceArgument *arg = (attractiveForceArgument *)rawArg;
  const graph_t *graph = arg->graph;

  for (int64_t i = startIndex; i < endIndex; i++) {
    double pointX = arg->Y[2 * i];
    double pointY = arg->Y[2 * i + 1];
    double forceX = 0.0, forceY = 0.0;
    for (int64_t k = graph->colptr[i]; k < graph->colptr[i + 1]; k++) {
      int64_t j = graph->row[k];
      double xDifference = pointX - arg->Y[2 * j];
      double yDifference = pointY - arg->Y[2 * j + 1];
      double forceCoefficient = arg->jointProbabilities[k] / (1.0 + xDifference * xDifference + yDifference * yDifference);
      forceX += forceCoefficient * xDifference;
      forceY += forceCoefficient * yDifference;
    }
    arg->attractiveForces[2 * i]     = forceX;
    arg->attractiveForces[2 * i + 1] = forceY;
  }
}

static void computeAttractiveForces(threadPool *pool, const graph_t *attractionGraph, const double *jointProbabilities,
                                    const double *Y, double *attractiveForces) {
  attractiveForceArgument arg = {attractionGraph, jointProbabilities, Y, attractiveForces};
  parallelFor(pool, attractionGraph->n, 64, attractiveForceWorker, &arg);
}

/* Phase 3: Quadtree build */
typedef struct {
  const double *Y;
  double *threadMinX;
  double *threadMaxX;
  double *threadMinY;
  double *threadMaxY;
} boundingBoxArgument;

static void boundingBoxWorker(int threadId, int64_t startIndex, int64_t endIndex, void *rawArg) {
  boundingBoxArgument *arg = (boundingBoxArgument *)rawArg;
  double localMinX = arg->threadMinX[threadId];
  double localMaxX = arg->threadMaxX[threadId];
  double localMinY = arg->threadMinY[threadId];
  double localMaxY = arg->threadMaxY[threadId];

  for (int64_t i = startIndex; i < endIndex; i++) {
    double pointX = arg->Y[2 * i], pointY = arg->Y[2 * i + 1];
    if (pointX < localMinX) localMinX = pointX;
    if (pointX > localMaxX) localMaxX = pointX;
    if (pointY < localMinY) localMinY = pointY;
    if (pointY > localMaxY) localMaxY = pointY;
  }

  arg->threadMinX[threadId] = localMinX;
  arg->threadMaxX[threadId] = localMaxX;
  arg->threadMinY[threadId] = localMinY;
  arg->threadMaxY[threadId] = localMaxY;
}

static int32_t createQuadTreeCell(quadTree *tree, double xCell, double yCell, double side) {
  if (tree->numberOfCells >= tree->capacityOfCells) {
    tree->capacityOfCells *= 2;
    tree->nodes = realloc(tree->nodes, (size_t)tree->capacityOfCells * sizeof(quadTreeNode));
    if (!tree->nodes) { perror("realloc quadtree"); exit(1); }
  }
  int32_t cellIndex = tree->numberOfCells++;
  quadTreeNode *cell = &tree->nodes[cellIndex];
  cell->xCell = xCell; cell->yCell = yCell; cell->side = side;
  cell->xCentreMass = 0.0; cell->yCentreMass = 0.0; cell->mass = 0;
  cell->child[0] = cell->child[1] = cell->child[2] = cell->child[3] = -1;
  cell->leafHead = -1; cell->leafCounter = 0;
  return cellIndex;
}

static void insertQuadTreePoint(quadTree *tree, int32_t cellIndex, int32_t pointIndex, const double *Y, int depth) {
  double pointX = Y[2 * (int64_t)pointIndex];
  double pointY = Y[2 * (int64_t)pointIndex + 1];

  while (1) {
    quadTreeNode *cell = &tree->nodes[cellIndex];
    if (cell->leafCounter >= 0) {
      if (cell->leafCounter < tree->leafCapacity || depth >= MAX_TREE_DEPTH) {
        tree->nextPoint[pointIndex] = cell->leafHead;
        cell->leafHead = pointIndex;
        cell->leafCounter++;
        return;
      }
      int32_t oldLeafHead = cell->leafHead;
      cell->leafHead = -1;
      cell->leafCounter = -1;
      while (oldLeafHead != -1) {
        int32_t nextPointIndex = tree->nextPoint[oldLeafHead];
        insertQuadTreePoint(tree, cellIndex, oldLeafHead, Y, depth);
        oldLeafHead = nextPointIndex;
      }
      cell = &tree->nodes[cellIndex];
    }

    int quadrant = (pointX >= cell->xCell ? 1 : 0) | (pointY >= cell->yCell ? 2 : 0);
    int32_t childIndex = cell->child[quadrant];
    if (childIndex == -1) {
      double halfSide = 0.5 * cell->side;
      double quarterSide = 0.25 * cell->side;
      double childXCell = cell->xCell + ((quadrant & 1) ? quarterSide : -quarterSide);
      double childYCell = cell->yCell + ((quadrant & 2) ? quarterSide : -quarterSide);
      childIndex = createQuadTreeCell(tree, childXCell, childYCell, halfSide);
      tree->nodes[cellIndex].child[quadrant] = childIndex;
    }
    cellIndex = childIndex;
    depth++;
  }
}

static void buildQuadTree(threadPool *pool, quadTree *tree, int64_t n, const double *Y, int32_t leafCapacity) {
  int effectiveThreads = (pool && pool->numThreads > 0) ? pool->numThreads : 1;
  double *threadMinX = malloc((size_t)effectiveThreads * sizeof(double));
  double *threadMaxX = malloc((size_t)effectiveThreads * sizeof(double));
  double *threadMinY = malloc((size_t)effectiveThreads * sizeof(double));
  double *threadMaxY = malloc((size_t)effectiveThreads * sizeof(double));
  if (!threadMinX || !threadMaxX || !threadMinY || !threadMaxY) { perror("malloc bbox"); exit(1); }

  for (int threadIdx = 0; threadIdx < effectiveThreads; threadIdx++) {
    threadMinX[threadIdx] = DBL_MAX;  threadMaxX[threadIdx] = -DBL_MAX;
    threadMinY[threadIdx] = DBL_MAX;  threadMaxY[threadIdx] = -DBL_MAX;
  }

  boundingBoxArgument bboxArg = {Y, threadMinX, threadMaxX, threadMinY, threadMaxY};
  parallelFor(pool, n, 4096, boundingBoxWorker, &bboxArg);

  double minX = DBL_MAX, maxX = -DBL_MAX;
  double minY = DBL_MAX, maxY = -DBL_MAX;
  for (int threadIdx = 0; threadIdx < effectiveThreads; threadIdx++) {
    if (threadMinX[threadIdx] < minX) minX = threadMinX[threadIdx];
    if (threadMaxX[threadIdx] > maxX) maxX = threadMaxX[threadIdx];
    if (threadMinY[threadIdx] < minY) minY = threadMinY[threadIdx];
    if (threadMaxY[threadIdx] > maxY) maxY = threadMaxY[threadIdx];
  }
  free(threadMinX); free(threadMaxX); free(threadMinY); free(threadMaxY);

  double span = fmax(maxX - minX, maxY - minY);
  double side = (span > 0.0) ? span * (1.0 + 1e-6) : 1.0;
  double xCell = 0.5 * (minX + maxX);
  double yCell = 0.5 * (minY + maxY);

  tree->capacityOfCells = (int32_t)(2 * n + 64);
  tree->numberOfCells = 0;
  tree->leafCapacity = leafCapacity;
  tree->nodes = malloc((size_t)tree->capacityOfCells * sizeof(quadTreeNode));
  tree->nextPoint = malloc((size_t)n * sizeof(int32_t));
  if (!tree->nodes || !tree->nextPoint) { perror("malloc quadtree"); exit(1); }

  createQuadTreeCell(tree, xCell, yCell, side);
  for (int64_t i = 0; i < n; i++) {
    insertQuadTreePoint(tree, 0, (int32_t)i, Y, 0);
  }
}

/* Phase 4 worker */
typedef struct {
  quadTree *tree;
  const double *Y;
} centerOfMassArgument;

static void leafCenterOfMassWorker(int threadId, int64_t startIndex, int64_t endIndex, void *rawArg) {
  (void)threadId;
  centerOfMassArgument *arg = (centerOfMassArgument *)rawArg;
  quadTree *tree = arg->tree;

  for (int64_t cellIndex = startIndex; cellIndex < endIndex; cellIndex++) {
    quadTreeNode *cell = &tree->nodes[cellIndex];
    if (cell->leafCounter >= 0) {
      double sumX = 0.0, sumY = 0.0;
      int64_t totalMass = 0;
      for (int32_t pointIndex = cell->leafHead; pointIndex != -1; pointIndex = tree->nextPoint[pointIndex]) {
        sumX += arg->Y[2 * (int64_t)pointIndex];
        sumY += arg->Y[2 * (int64_t)pointIndex + 1];
        totalMass++;
      }
      cell->mass = totalMass;
      if (totalMass > 0) {
        double inverseMass = 1.0 / (double)totalMass;
        cell->xCentreMass = sumX * inverseMass;
        cell->yCentreMass = sumY * inverseMass;
      }
    }
  }
}

static void computeCentersOfMass(threadPool *pool, quadTree *tree, const double *Y) {
  centerOfMassArgument arg = {tree, Y};
  parallelFor(pool, tree->numberOfCells, 256, leafCenterOfMassWorker, &arg);

  for (int32_t cellIndex = tree->numberOfCells - 1; cellIndex >= 0; cellIndex--) {
    quadTreeNode *cell = &tree->nodes[cellIndex];
    if (cell->leafCounter < 0) {
      double sumX = 0.0, sumY = 0.0;
      int64_t totalMass = 0;
      for (int quadrant = 0; quadrant < 4; quadrant++) {
        int32_t childIndex = cell->child[quadrant];
        if (childIndex != -1) {
          quadTreeNode *childCell = &tree->nodes[childIndex];
          totalMass += childCell->mass;
          sumX += (double)childCell->mass * childCell->xCentreMass;
          sumY += (double)childCell->mass * childCell->yCentreMass;
        }
      }
      cell->mass = totalMass;
      if (totalMass > 0) {
        double inverseMass = 1.0 / (double)totalMass;
        cell->xCentreMass = sumX * inverseMass;
        cell->yCentreMass = sumY * inverseMass;
      }
    }
  }
}

/* Phase 5 workers */
typedef struct {
  const quadTree *tree;
  int64_t n;
  const double *Y;
  double thetaSquared;
  double *repulsiveForces;
  double *threadZ;
  double inverseZ;
} repulsiveForceArgument;

static void barnesHutWorker(int threadId, int64_t startIndex, int64_t endIndex, void *rawArg) {
  repulsiveForceArgument *arg = (repulsiveForceArgument *)rawArg;
  const quadTree *tree = arg->tree;
  double thetaSquared = arg->thetaSquared;
  double threadLocalZ = 0.0;
  int32_t stack[256];

  for (int64_t i = startIndex; i < endIndex; i++) {
    double pointX = arg->Y[2 * i];
    double pointY = arg->Y[2 * i + 1];
    double forceX = 0.0, forceY = 0.0, localZ = 0.0;

    int stackTop = 0;
    stack[stackTop++] = 0;

    while (stackTop > 0) {
      int32_t cellIndex = stack[--stackTop];
      const quadTreeNode *cell = &tree->nodes[cellIndex];
      if (cell->mass == 0) continue;

      if (cell->leafCounter >= 0) {
        for (int32_t pointIndex = cell->leafHead; pointIndex != -1; pointIndex = tree->nextPoint[pointIndex]) {
          if ((int64_t)pointIndex == i) continue;
          double xDifference = pointX - arg->Y[2 * (int64_t)pointIndex];
          double yDifference = pointY - arg->Y[2 * (int64_t)pointIndex + 1];
          double invDistSq = 1.0 / (1.0 + xDifference * xDifference + yDifference * yDifference);
          double invDistSq2 = invDistSq * invDistSq;
          localZ += invDistSq;
          forceX += invDistSq2 * xDifference;
          forceY += invDistSq2 * yDifference;
        }
      } else {
        double xDifference = pointX - cell->xCentreMass;
        double yDifference = pointY - cell->yCentreMass;
        double squaredDistance = xDifference * xDifference + yDifference * yDifference;
        double cellDiagSquared = 2.0 * cell->side * cell->side;

        if (cellDiagSquared < thetaSquared * squaredDistance) {
          double invDistSq = 1.0 / (1.0 + squaredDistance);
          double invDistSq2 = invDistSq * invDistSq;
          double cellMass = (double)cell->mass;
          localZ += cellMass * invDistSq;
          forceX += cellMass * invDistSq2 * xDifference;
          forceY += cellMass * invDistSq2 * yDifference;
        } else {
          /* Worst-case DFS stack entries: 3 * MAX_TREE_DEPTH + 1 = 151 < 256 */
          for (int quadrant = 0; quadrant < 4; quadrant++) {
            if (cell->child[quadrant] != -1) {
              assert(stackTop < 256);
              stack[stackTop++] = cell->child[quadrant];
            }
          }
        }
      }
    }

    arg->repulsiveForces[2 * i]     = forceX;
    arg->repulsiveForces[2 * i + 1] = forceY;
    threadLocalZ += localZ;
  }

  arg->threadZ[threadId] += threadLocalZ;
}

static void directRepulsiveWorker(int threadId, int64_t startIndex, int64_t endIndex, void *rawArg) {
  repulsiveForceArgument *arg = (repulsiveForceArgument *)rawArg;
  int64_t n = arg->n;
  double threadLocalZ = 0.0;

  for (int64_t i = startIndex; i < endIndex; i++) {
    double pointX = arg->Y[2 * i], pointY = arg->Y[2 * i + 1];
    double forceX = 0.0, forceY = 0.0, localZ = 0.0;
    for (int64_t j = 0; j < n; j++) {
      if (i == j) continue;
      double xDifference = pointX - arg->Y[2 * j];
      double yDifference = pointY - arg->Y[2 * j + 1];
      double invDistSq = 1.0 / (1.0 + xDifference * xDifference + yDifference * yDifference);
      double invDistSq2 = invDistSq * invDistSq;
      localZ += invDistSq;
      forceX += invDistSq2 * xDifference;
      forceY += invDistSq2 * yDifference;
    }
    arg->repulsiveForces[2 * i]     = forceX;
    arg->repulsiveForces[2 * i + 1] = forceY;
    threadLocalZ += localZ;
  }

  arg->threadZ[threadId] += threadLocalZ;
}

static void normalizeRepulsiveWorker(int threadId, int64_t startIndex, int64_t endIndex, void *rawArg) {
  (void)threadId;
  repulsiveForceArgument *arg = (repulsiveForceArgument *)rawArg;
  for (int64_t i = startIndex; i < endIndex; i++) {
    arg->repulsiveForces[i] *= arg->inverseZ;
  }
}

static double computeRepulsiveForcesBH(threadPool *pool, const quadTree *tree, int64_t n,
                                       const double *Y, double theta, double *repulsiveForces) {
  int effectiveThreads = (pool && pool->numThreads > 0) ? pool->numThreads : 1;
  double *threadZ = calloc((size_t)effectiveThreads, sizeof(double));
  repulsiveForceArgument arg = {tree, n, Y, theta * theta, repulsiveForces, threadZ, 0.0};

  parallelFor(pool, n, 32, barnesHutWorker, &arg);

  double Z = 0.0;
  for (int threadIdx = 0; threadIdx < effectiveThreads; threadIdx++) Z += threadZ[threadIdx];
  free(threadZ);

  arg.inverseZ = 1.0 / Z;
  parallelFor(pool, 2 * n, 4096, normalizeRepulsiveWorker, &arg);
  return Z;
}

static double computeRepulsiveForcesDirect(threadPool *pool, int64_t n, const double *Y, double *repulsiveForces) {
  int effectiveThreads = (pool && pool->numThreads > 0) ? pool->numThreads : 1;
  double *threadZ = calloc((size_t)effectiveThreads, sizeof(double));
  repulsiveForceArgument arg = {NULL, n, Y, 0.0, repulsiveForces, threadZ, 0.0};

  parallelFor(pool, n, 32, directRepulsiveWorker, &arg);

  double Z = 0.0;
  for (int threadIdx = 0; threadIdx < effectiveThreads; threadIdx++) Z += threadZ[threadIdx];
  free(threadZ);

  arg.inverseZ = 1.0 / Z;
  parallelFor(pool, 2 * n, 4096, normalizeRepulsiveWorker, &arg);
  return Z;
}

typedef struct {
  const double *attractiveForces;
  const double *repulsiveForces;
  double *gradient;
} gradientArgument;

static void gradientWorker(int threadId, int64_t startIndex, int64_t endIndex, void *rawArg) {
  (void)threadId;
  gradientArgument *arg = (gradientArgument *)rawArg;
  for (int64_t i = startIndex; i < endIndex; i++) {
    arg->gradient[i] = 4.0 * (arg->attractiveForces[i] - arg->repulsiveForces[i]);
  }
}

static void saveMatResults(const char *prefix, int64_t n, const double *beta,
                           const double *attractiveForces, const double *repulsiveForces, double Z) {
  char filePath[4096];
  snprintf(filePath, sizeof filePath, "%s.mat", prefix);
  mat_t *matFile = Mat_CreateVer(filePath, NULL, MAT_FT_MAT73);
  if (!matFile) { fprintf(stderr, "Failed to create %s\n", filePath); return; }

  size_t betaDims[2]  = {(size_t)n, 1};
  size_t forceDims[2] = {2, (size_t)n};
  size_t zDims[2]     = {1, 1};

  matvar_t *betaVar = Mat_VarCreate("beta",  MAT_C_DOUBLE, MAT_T_DOUBLE, 2, betaDims,  (void *)beta,             0);
  matvar_t *attrVar = Mat_VarCreate("Fattr", MAT_C_DOUBLE, MAT_T_DOUBLE, 2, forceDims, (void *)attractiveForces, 0);
  matvar_t *repVar  = Mat_VarCreate("Frep",  MAT_C_DOUBLE, MAT_T_DOUBLE, 2, forceDims, (void *)repulsiveForces,  0);
  matvar_t *zVar    = Mat_VarCreate("Z",     MAT_C_DOUBLE, MAT_T_DOUBLE, 2, zDims,     &Z,                       0);

  if (betaVar) { Mat_VarWrite(matFile, betaVar, MAT_COMPRESSION_ZLIB); Mat_VarFree(betaVar); }
  if (attrVar) { Mat_VarWrite(matFile, attrVar, MAT_COMPRESSION_ZLIB); Mat_VarFree(attrVar); }
  if (repVar)  { Mat_VarWrite(matFile, repVar,  MAT_COMPRESSION_ZLIB); Mat_VarFree(repVar); }
  if (zVar)    { Mat_VarWrite(matFile, zVar,    MAT_COMPRESSION_NONE); Mat_VarFree(zVar); }
  Mat_Close(matFile);
}

static double maxRelativeError(const double *computed, const double *reference, int64_t length) {
  double maxDiff = 0.0, maxRef = 0.0;
  for (int64_t i = 0; i < length; i++) {
    double diff = fabs(computed[i] - reference[i]);
    double absRef = fabs(reference[i]);
    if (diff > maxDiff) maxDiff = diff;
    if (absRef > maxRef) maxRef = absRef;
  }
  return (maxRef > 0.0) ? (maxDiff / maxRef) : maxDiff;
}

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "Usage: %s <graph_base> [theta] [leafCapacity] [numThreads] [--direct] [--save <prefix>]\n", argv[0]);
    return 1;
  }

  const char *basePath = argv[1];
  const char *savePrefix = NULL;
  double theta = 0.5;
  int32_t leafCapacity = 16;
  int numThreads = 0;
  int useDirect = 0;
  int posArgIndex = 0;

  for (int argIdx = 2; argIdx < argc; argIdx++) {
    if (strcmp(argv[argIdx], "--direct") == 0) useDirect = 1;
    else if (strcmp(argv[argIdx], "--save") == 0 && argIdx + 1 < argc) savePrefix = argv[++argIdx];
    else {
      if (posArgIndex == 0) theta = atof(argv[argIdx]);
      else if (posArgIndex == 1) leafCapacity = (int32_t)atoi(argv[argIdx]);
      else if (posArgIndex == 2) numThreads = atoi(argv[argIdx]);
      posArgIndex++;
    }
  }

  if (numThreads <= 0) {
    long numCpus = sysconf(_SC_NPROCESSORS_ONLN);
    numThreads = (numCpus > 0) ? (int)numCpus : 4;
  }

  graph_t graph; state_t state; ref_t reference;
  if (read_graph(basePath, &graph) || read_state(basePath, &state) || read_ref(basePath, &reference)) return 1;

  int64_t n = graph.n;
  double *beta               = malloc((size_t)n * sizeof(double));
  double *jointProbabilities = malloc((size_t)graph.nnz * sizeof(double));
  double *attractiveForces   = malloc((size_t)(2 * n) * sizeof(double));
  double *repulsiveForces    = malloc((size_t)(2 * n) * sizeof(double));
  double *gradient           = malloc((size_t)(2 * n) * sizeof(double));

  threadPool pool;
  createThreadPool(&pool, numThreads);

  double timeStart = giveTime();
  computeProbability(&pool, &graph, state.u, beta, jointProbabilities);
  double timeAfterProb = giveTime();

  computeAttractiveForces(&pool, &graph, jointProbabilities, state.Y0, attractiveForces);
  double timeAfterAttr = giveTime();

  double timeAfterTree = timeAfterAttr, timeAfterMass = timeAfterAttr, timeAfterRep = timeAfterAttr, Z = 0.0;
  quadTree tree = {0};

  if (useDirect) {
    Z = computeRepulsiveForcesDirect(&pool, n, state.Y0, repulsiveForces);
    timeAfterRep = giveTime();
  } else {
    buildQuadTree(&pool, &tree, n, state.Y0, leafCapacity);
    timeAfterTree = giveTime();
    computeCentersOfMass(&pool, &tree, state.Y0);
    timeAfterMass = giveTime();
    Z = computeRepulsiveForcesBH(&pool, &tree, n, state.Y0, theta, repulsiveForces);
    timeAfterRep = giveTime();
  }

  gradientArgument gradientArg = {attractiveForces, repulsiveForces, gradient};
  parallelFor(&pool, 2 * n, 4096, gradientWorker, &gradientArg);
  double timeEnd = giveTime();

  destroyThreadPool(&pool);

  printf("=== Pthreads t-SNE Gradient (threads=%d): %s (n=%lld, nnz=%lld, u=%g, theta=%g, leafCapacity=%d) ===\n",
         numThreads, basePath, (long long)n, (long long)graph.nnz, state.u, theta, leafCapacity);
  printf("Timings (s):\n");
  printf("  1. Compute P (bisect + sym): %.6f s\n", timeAfterProb - timeStart);
  printf("  2. Attractive forces (Fattr): %.6f s\n", timeAfterAttr - timeAfterProb);
  if (!useDirect) {
    printf("  3. Quadtree build (%d cells): %.6f s\n", tree.numberOfCells, timeAfterTree - timeAfterAttr);
    printf("  4. Centers of mass:          %.6f s\n", timeAfterMass - timeAfterTree);
    printf("  5. Barnes-Hut walk (Frep,Z): %.6f s\n", timeAfterRep - timeAfterMass);
  } else {
    printf("  3-5. Direct O(n^2) Frep, Z:  %.6f s\n", timeAfterRep - timeAfterAttr);
  }
  printf("  Total compute time:          %.6f s\n", timeEnd - timeStart);

  printf("\nVerification vs reference:\n");
  printf("  Z:     computed = %.10g, ref = %.10g, rel_err = %.3e\n", Z, reference.Z, fabs(Z - reference.Z) / reference.Z);
  printf("  beta:  max_rel_err = %.3e\n", maxRelativeError(beta, reference.beta, n));
  printf("  Fattr: max_rel_err = %.3e\n", maxRelativeError(attractiveForces, reference.Fattr, 2 * n));
  printf("  Frep:  max_rel_err = %.3e\n", maxRelativeError(repulsiveForces, reference.Frep, 2 * n));

  if (savePrefix) saveMatResults(savePrefix, n, beta, attractiveForces, repulsiveForces, Z);

  free(tree.nodes); free(tree.nextPoint);
  free(beta); free(jointProbabilities); free(attractiveForces); free(repulsiveForces); free(gradient);
  free_graph(&graph); free(state.Y0); free(reference.beta); free(reference.Fattr); free(reference.Frep);
  return 0;
}