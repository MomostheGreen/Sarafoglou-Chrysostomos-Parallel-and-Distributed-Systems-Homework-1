#include "data.h"
#include <assert.h>
#include <float.h>
#include <math.h>
#include <matio.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

static void computeProbability(const graph_t *probabilityGraph, double perplexity, double *beta, double *jointProbabilities) {
  int64_t n = probabilityGraph->n;
  double *conditionalProbabilities = malloc((size_t)probabilityGraph->nnz * sizeof(double));
  if (!conditionalProbabilities) { perror("malloc conditionalProbabilities"); exit(1); }

  int64_t maxDegree = 0;
  for (int64_t i = 0; i < n; i++) {
    int64_t degree = probabilityGraph->colptr[i + 1] - probabilityGraph->colptr[i];
    if (degree > maxDegree) maxDegree = degree;
  }

  #pragma omp parallel
  {
    double *normalisedWeight = malloc((size_t)(maxDegree > 0 ? maxDegree : 1) * sizeof(double));
    double *probabilityBuffer = malloc((size_t)(maxDegree > 0 ? maxDegree : 1) * sizeof(double));
    if (!normalisedWeight || !probabilityBuffer) { perror("malloc thread buffers"); exit(1); }

    #pragma omp for schedule(dynamic, 64)
    for (int64_t i = 0; i < n; i++) {
      int64_t columnStart = probabilityGraph->colptr[i];
      int64_t currentDegree = probabilityGraph->colptr[i + 1] - columnStart;
      if (currentDegree <= 0) {
        beta[i] = 0.0;
        continue;
      }

      double minWeight = probabilityGraph->val[columnStart], maxWeight = probabilityGraph->val[columnStart];
      for (int64_t idx = 1; idx < currentDegree; idx++) {
        double edgeWeight = probabilityGraph->val[columnStart + idx];
        if (edgeWeight < minWeight) minWeight = edgeWeight;
        if (edgeWeight > maxWeight) maxWeight = edgeWeight;
      }

      if (currentDegree == 1 || perplexity >= (double)currentDegree || (maxWeight - minWeight) <= 1e-15 * maxWeight) {
        beta[i] = 0.0;
        double inverseDegree = 1.0 / (double)currentDegree;
        for (int64_t idx = 0; idx < currentDegree; idx++) conditionalProbabilities[columnStart + idx] = inverseDegree;
        continue;
      }

      double inverseMaxWeight = 1.0 / maxWeight;
      for (int64_t idx = 0; idx < currentDegree; idx++) {
        normalisedWeight[idx] = probabilityGraph->val[columnStart + idx] * inverseMaxWeight;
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

      beta[i] = middleBeta;
      for (int64_t idx = 0; idx < currentDegree; idx++) {
        conditionalProbabilities[columnStart + idx] = probabilityBuffer[idx];
      }
    }

    free(normalisedWeight);
    free(probabilityBuffer);
  }

  double normalFactor = 1.0 / (2.0 * (double)n);
  #pragma omp parallel for schedule(dynamic, 64)
  for (int64_t i = 0; i < n; i++) {
    for (int64_t k = probabilityGraph->colptr[i]; k < probabilityGraph->colptr[i + 1]; k++) {
      int64_t j = probabilityGraph->row[k];
      int64_t reverseK = findEdge(probabilityGraph, j, i);
      double reverseProb = (reverseK >= 0) ? conditionalProbabilities[reverseK] : 0.0;
      jointProbabilities[k] = (conditionalProbabilities[k] + reverseProb) * normalFactor;
    }
  }

  free(conditionalProbabilities);
}

static void computeAttractiveForces(const graph_t *attractionGraph, const double *jointProbabilities, const double *Y, double *attractiveForces) {
  int64_t n = attractionGraph->n;
  #pragma omp parallel for schedule(dynamic, 64)
  for (int64_t i = 0; i < n; i++) {
    double pointX = Y[2 * i];
    double pointY = Y[2 * i + 1];
    double forceX = 0.0, forceY = 0.0;
    for (int64_t k = attractionGraph->colptr[i]; k < attractionGraph->colptr[i + 1]; k++) {
      int64_t j = attractionGraph->row[k];
      double xDifference = pointX - Y[2 * j];
      double yDifference = pointY - Y[2 * j + 1];
      double forceCoefficient = jointProbabilities[k] / (1.0 + xDifference * xDifference + yDifference * yDifference);
      forceX += forceCoefficient * xDifference;
      forceY += forceCoefficient * yDifference;
    }
    attractiveForces[2 * i]     = forceX;
    attractiveForces[2 * i + 1] = forceY;
  }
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

static void buildQuadTree(quadTree *tree, int64_t n, const double *Y, int32_t leafCapacity) {
  double minX = DBL_MAX, maxX = -DBL_MAX;
  double minY = DBL_MAX, maxY = -DBL_MAX;

  #pragma omp parallel for reduction(min:minX,minY) reduction(max:maxX,maxY)
  for (int64_t i = 0; i < n; i++) {
    double pointX = Y[2 * i], pointY = Y[2 * i + 1];
    if (pointX < minX) minX = pointX;
    if (pointX > maxX) maxX = pointX;
    if (pointY < minY) minY = pointY;
    if (pointY > maxY) maxY = pointY;
  }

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

static void computeCentersOfMass(quadTree *tree, const double *Y) {
  int32_t numberOfCells = tree->numberOfCells;

  #pragma omp parallel for schedule(static)
  for (int32_t cellIndex = 0; cellIndex < numberOfCells; cellIndex++) {
    quadTreeNode *cell = &tree->nodes[cellIndex];
    if (cell->leafCounter >= 0) {
      double sumX = 0.0, sumY = 0.0;
      int64_t totalMass = 0;
      for (int32_t pointIndex = cell->leafHead; pointIndex != -1; pointIndex = tree->nextPoint[pointIndex]) {
        sumX += Y[2 * (int64_t)pointIndex];
        sumY += Y[2 * (int64_t)pointIndex + 1];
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

  for (int32_t cellIndex = numberOfCells - 1; cellIndex >= 0; cellIndex--) {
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

static double computeRepulsiveForcesBH(const quadTree *tree, int64_t n, const double *Y,
                                       double theta, double *repulsiveForces) {
  double thetaSquared = theta * theta;
  double Z = 0.0;

  #pragma omp parallel for schedule(dynamic, 32) reduction(+:Z)
  for (int64_t i = 0; i < n; i++) {
    int32_t stack[256];
    double pointX = Y[2 * i];
    double pointY = Y[2 * i + 1];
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
          double xDifference = pointX - Y[2 * (int64_t)pointIndex];
          double yDifference = pointY - Y[2 * (int64_t)pointIndex + 1];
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

    repulsiveForces[2 * i]     = forceX;
    repulsiveForces[2 * i + 1] = forceY;
    Z += localZ;
  }

  double inverseZ = 1.0 / Z;
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < 2 * n; i++) repulsiveForces[i] *= inverseZ;
  return Z;
}

static double computeRepulsiveForcesDirect(int64_t n, const double *Y, double *repulsiveForces) {
  double Z = 0.0;
  #pragma omp parallel for schedule(dynamic, 32) reduction(+:Z)
  for (int64_t i = 0; i < n; i++) {
    double pointX = Y[2 * i], pointY = Y[2 * i + 1];
    double forceX = 0.0, forceY = 0.0, localZ = 0.0;
    for (int64_t j = 0; j < n; j++) {
      if (i == j) continue;
      double xDifference = pointX - Y[2 * j];
      double yDifference = pointY - Y[2 * j + 1];
      double invDistSq = 1.0 / (1.0 + xDifference * xDifference + yDifference * yDifference);
      double invDistSq2 = invDistSq * invDistSq;
      localZ += invDistSq;
      forceX += invDistSq2 * xDifference;
      forceY += invDistSq2 * yDifference;
    }
    repulsiveForces[2 * i]     = forceX;
    repulsiveForces[2 * i + 1] = forceY;
    Z += localZ;
  }
  double inverseZ = 1.0 / Z;
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < 2 * n; i++) repulsiveForces[i] *= inverseZ;
  return Z;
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

  if (numThreads > 0) omp_set_num_threads(numThreads);
  int activeThreads = omp_get_max_threads();

  graph_t graph; state_t state; ref_t reference;
  if (read_graph(basePath, &graph) || read_state(basePath, &state) || read_ref(basePath, &reference)) return 1;

  int64_t n = graph.n;
  double *beta               = malloc((size_t)n * sizeof(double));
  double *jointProbabilities = malloc((size_t)graph.nnz * sizeof(double));
  double *attractiveForces   = malloc((size_t)(2 * n) * sizeof(double));
  double *repulsiveForces    = malloc((size_t)(2 * n) * sizeof(double));
  double *gradient           = malloc((size_t)(2 * n) * sizeof(double));

  double timeStart = giveTime();
  computeProbability(&graph, state.u, beta, jointProbabilities);
  double timeAfterProb = giveTime();

  computeAttractiveForces(&graph, jointProbabilities, state.Y0, attractiveForces);
  double timeAfterAttr = giveTime();

  double timeAfterTree = timeAfterAttr, timeAfterMass = timeAfterAttr, timeAfterRep = timeAfterAttr, Z = 0.0;
  quadTree tree = {0};

  if (useDirect) {
    Z = computeRepulsiveForcesDirect(n, state.Y0, repulsiveForces);
    timeAfterRep = giveTime();
  } else {
    buildQuadTree(&tree, n, state.Y0, leafCapacity);
    timeAfterTree = giveTime();
    computeCentersOfMass(&tree, state.Y0);
    timeAfterMass = giveTime();
    Z = computeRepulsiveForcesBH(&tree, n, state.Y0, theta, repulsiveForces);
    timeAfterRep = giveTime();
  }

  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < 2 * n; i++) {
    gradient[i] = 4.0 * (attractiveForces[i] - repulsiveForces[i]);
  }
  double timeEnd = giveTime();

  printf("=== OpenMP t-SNE Gradient (threads=%d): %s (n=%lld, nnz=%lld, u=%g, theta=%g, leafCapacity=%d) ===\n",
         activeThreads, basePath, (long long)n, (long long)graph.nnz, state.u, theta, leafCapacity);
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