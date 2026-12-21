#include "duckdb/optimizer/limit_pushdown_scan.hpp"

#include "duckdb/common/operator/add.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"

namespace duckdb {

//! The total number of rows a constant LIMIT/OFFSET needs from its child, or invalid
static optional_idx GetTotalLimit(const LogicalLimit &limit) {
	if (limit.limit_val.Type() != LimitNodeType::CONSTANT_VALUE) {
		return optional_idx();
	}
	if (limit.offset_val.Type() != LimitNodeType::CONSTANT_VALUE && limit.offset_val.Type() != LimitNodeType::UNSET) {
		return optional_idx();
	}
	idx_t total = limit.limit_val.GetConstantValue();
	if (limit.offset_val.Type() == LimitNodeType::CONSTANT_VALUE &&
	    !TryAddOperator::Operation(total, limit.offset_val.GetConstantValue(), total)) {
		return optional_idx();
	}
	if (total == DConstants::INVALID_INDEX) {
		// cannot be represented as a valid optional_idx
		return optional_idx();
	}
	return optional_idx(total);
}

void LimitPushdownScan::TryPushLimit(LogicalOperator &limit_op) {
	auto &limit = limit_op.Cast<LogicalLimit>();
	auto total_limit = GetTotalLimit(limit);
	if (!total_limit.IsValid()) {
		return;
	}
	// walk through projections towards the scan - they emit exactly one row per input row
	reference<LogicalOperator> child = *limit_op.children[0];
	while (child.get().type == LogicalOperatorType::LOGICAL_PROJECTION) {
		child = *child.get().children[0];
	}
	if (child.get().type != LogicalOperatorType::LOGICAL_GET) {
		return;
	}
	auto &get = child.get().Cast<LogicalGet>();
	if (!get.function.row_limit_pushdown) {
		// the function does not act on the hint
		return;
	}
	if (!get.children.empty()) {
		// in-out functions emit several rows per input row
		return;
	}
	if (get.extra_info.sample_options) {
		// the sample decides which rows the scan emits - stopping early would skew it
		return;
	}
	if (get.row_group_order_options) {
		// the scan already reorders and prunes row groups for an ORDER BY + LIMIT
		return;
	}
	if (get.dynamic_filters) {
		// filters that arrive while the scan runs make the emitted row count unknowable up front
		return;
	}
	if (!get.scan_row_limit.IsValid() || total_limit.GetIndex() < get.scan_row_limit.GetIndex()) {
		get.scan_row_limit = total_limit;
	}
}

void LimitPushdownScan::Optimize(LogicalOperator &op) {
	if (op.type == LogicalOperatorType::LOGICAL_LIMIT) {
		TryPushLimit(op);
	}
	for (auto &child : op.children) {
		Optimize(*child);
	}
}

} // namespace duckdb
