#include "ConvertDotCommon.h"

#include "cpu/include/TritonCPUTransforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir {
namespace triton {
namespace cpu {
#define GEN_PASS_DEF_CONVERTDOTTORVV
#include "cpu/include/TritonCPUTransforms/Passes.h.inc"
} // namespace cpu
} // namespace triton
} // namespace mlir

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::cpu;

namespace {

struct RvvDotOpCandidate {
  cpu::DotOp op;
  Type lhsElemTy;
  Type rhsElemTy;
  Type accElemTy;
  int64_t accVecSize;
  int64_t accRows;
  bool keepAccOnRegs = false;
  MemBuffer lhsBuf;
  MemBuffer rhsBuf;
};

bool isSupportedRvvFloat(Type ty) {
  return ty.isF32() || ty.isF64();
}

bool checkRvvElemTypes(Type lhsElemTy, Type rhsElemTy, Type accElemTy,
                       Type resElemTy, RvvDotOpCandidate &candidate) {
  if (!isSupportedRvvFloat(lhsElemTy) || !isSupportedRvvFloat(rhsElemTy) ||
      !isSupportedRvvFloat(accElemTy) || !isSupportedRvvFloat(resElemTy)) {
    LDBG("Drop RVV candidate: all types must be f32 or f64, got lhs="
         << lhsElemTy << " rhs=" << rhsElemTy << " acc=" << accElemTy
         << " res=" << resElemTy);
    return false;
  }

  candidate.lhsElemTy = lhsElemTy;
  candidate.rhsElemTy = rhsElemTy;
  candidate.accElemTy = accElemTy;
  return true;
}

bool isRvvCandidate(cpu::DotOp op, RvvDotOpCandidate &candidate) {
  auto lhsTy = cast<VectorType>(op.getA().getType());
  auto rhsTy = cast<VectorType>(op.getB().getType());
  auto accTy = cast<VectorType>(op.getC().getType());
  auto resTy = cast<VectorType>(op.getResult().getType());

  if (lhsTy.getRank() != 2 || rhsTy.getRank() != 2 || accTy.getRank() != 2) {
    LDBG("Drop RVV candidate: non-2D input.");
    return false;
  }

  Type lhsElemTy = lhsTy.getElementType();
  Type rhsElemTy = rhsTy.getElementType();
  Type accElemTy = accTy.getElementType();
  Type resElemTy = resTy.getElementType();

  if (!checkRvvElemTypes(lhsElemTy, rhsElemTy, accElemTy, resElemTy,
                         candidate))
    return false;

  candidate.op = op;
  candidate.accVecSize = accTy.getShape()[1];
  candidate.accRows = accTy.getShape()[0];
  candidate.keepAccOnRegs = isLoopCarriedAcc(op.getC());

  candidate.lhsBuf = findInputBuffer(op.getA(), true);
  candidate.rhsBuf = findInputBuffer(op.getB(), false);

  return true;
}

LogicalResult convertRvvCandidate(RvvDotOpCandidate &candidate,
                                  PatternRewriter &rewriter) {
  cpu::DotOp op = candidate.op;
  Location loc = op.getLoc();

  auto lhsTy = cast<VectorType>(op.getA().getType());
  auto rhsTy = cast<VectorType>(op.getB().getType());
  int64_t M = lhsTy.getShape()[0];
  int64_t K = lhsTy.getShape()[1];
  int64_t N = rhsTy.getShape()[1];

  Type elemTy = candidate.accElemTy;
  auto accVecTy = VectorType::get({N}, elemTy);

  Value acc = op.getC();
  Value lhs = op.getA();
  Value rhs = op.getB();

  SmallVector<Value> accRows;
  for (int64_t m = 0; m < M; ++m) {
    accRows.push_back(
        vector::ExtractOp::create(rewriter, loc, acc, ArrayRef<int64_t>{m}));
  }

  for (int64_t m = 0; m < M; ++m) {
    for (int64_t k = 0; k < K; ++k) {
      Value lhsElem = vector::ExtractOp::create(
          rewriter, loc, lhs, ArrayRef<int64_t>{m, k});
      Value lhsSplat = vector::BroadcastOp::create(rewriter, loc, accVecTy, lhsElem);

      Value rhsRow = vector::ExtractOp::create(
          rewriter, loc, rhs, ArrayRef<int64_t>{k});

      accRows[m] = vector::FMAOp::create(rewriter, loc, lhsSplat, rhsRow,
                                          accRows[m]);
    }
  }

  Value result = acc;
  for (int64_t m = 0; m < M; ++m) {
    result = vector::InsertOp::create(rewriter, loc, accRows[m], result,
                                      ArrayRef<int64_t>{m});
  }

  rewriter.replaceOp(op, result);
  return success();
}

struct ConvertDotToRVV
    : public triton::cpu::impl::ConvertDotToRVVBase<ConvertDotToRVV> {
  ConvertDotToRVV() = default;

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp mod = getOperation();

    SmallVector<RvvDotOpCandidate, 1> candidates;
    mod->walk([&candidates](cpu::DotOp op) {
      RvvDotOpCandidate candidate;
      if (isRvvCandidate(op, candidate)) {
        LLVM_DEBUG({
          LDBG("Found RVV candidate");
          LDBG("  Op: " << candidate.op);
          LDBG("  LhsElemTy: " << candidate.lhsElemTy);
          LDBG("  RhsElemTy: " << candidate.rhsElemTy);
          LDBG("  AccElemTy: " << candidate.accElemTy);
          LDBG("  AccVecSize: " << candidate.accVecSize);
          LDBG("  AccRows: " << candidate.accRows);
        });
        candidates.push_back(candidate);
      }
      return WalkResult::advance();
    });

    for (auto &candidate : candidates) {
      LDBG("Starting RVV conversion of candidate: " << candidate.op);
      PatternRewriter rewriter(context);
      rewriter.setInsertionPoint(candidate.op);
      if (succeeded(convertRvvCandidate(candidate, rewriter))) {
        LDBG("RVV conversion succeeded!");
      } else {
        LDBG("RVV conversion failed!");
      }
    }
  }
};

} // namespace

namespace mlir {
namespace triton {
namespace cpu {

std::unique_ptr<OperationPass<ModuleOp>> createConvertDotToRVV() {
  return std::make_unique<ConvertDotToRVV>();
}

} // namespace cpu
} // namespace triton
} // namespace mlir
