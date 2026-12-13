#include "catch.hpp"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/parallel/async_result.hpp"
#include "duckdb/function/cast/cast_function_set.hpp"
#include "duckdb/function/cast/default_casts.hpp"
#include "duckdb/common/vector/vector_writer.hpp"
#include "duckdb/parser/parsed_data/create_scalar_function_info.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/table_filter_set.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/table/column_data.hpp"
#include "duckdb/storage/table/column_segment.hpp"
#include "duckdb/storage/table/row_group.hpp"
#include "duckdb/storage/table/row_group_collection.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/transaction/local_storage.hpp"
#include "test_helpers.hpp"

#include <future>
#include <thread>

using namespace duckdb;

namespace {

// Appends an empty transient segment that starts after a gap in the row ids, past the end of the column
idx_t AppendSegmentAfterGap(ClientContext &context, ColumnData &column) {
	auto &segment_tree = column.GetSegmentTree();
	auto lock = segment_tree.Lock();
	auto end = segment_tree.GetLastSegment(lock)->GetRowEnd();
	auto &db = DatabaseInstance::GetDatabase(context);
	auto function = DBConfig::GetConfig(db).GetCompressionFunction(CompressionType::COMPRESSION_UNCOMPRESSED,
	                                                               column.type.InternalType());
	auto segment = ColumnSegment::CreateTransientSegment(
	    db, function.get(), column.type, column.GetBlockManager().GetBlockSize(), column.GetBlockManager());
	segment_tree.AppendSegment(lock, shared_ptr<ColumnSegment>(std::move(segment)), end + STANDARD_VECTOR_SIZE);
	return end;
}

// Pin the reader's snapshot, then run just the append phase of the writer's commit.
DataTable &StartAppend(Connection &reader, Connection &writer, const string &insert) {
	reader.BeginTransaction();
	auto &table =
	    Catalog::GetEntry<TableCatalogEntry>(*reader.context, QualifiedName(INVALID_CATALOG, DEFAULT_SCHEMA, "t"));
	writer.BeginTransaction();
	REQUIRE_NO_FAIL(writer.Query(insert));
	LocalStorage::Get(*writer.context, table.catalog).Commit(writer.context->GetContext(), nullptr);
	return table.GetStorage();
}

void FailCommit(Connection &writer, bool conflict) {
	if (conflict) {
		// A catalog conflict aborts the commit before the append gets a commit ID.
		Connection other(DatabaseInstance::GetDatabase(*writer.context));
		REQUIRE_NO_FAIL(other.Query("COMMENT ON TABLE t IS 'x'"));
		REQUIRE_THROWS_WITH(writer.Commit(), Catch::Contains("another transaction has"));
	} else {
		REQUIRE_NO_FAIL(writer.Query("SET debug_force_commit_failure = true"));
		REQUIRE_THROWS_WITH(writer.Commit(), Catch::Contains("Forced commit failure"));
		REQUIRE_NO_FAIL(writer.Query("SET debug_force_commit_failure = false"));
	}
}

struct ReentrantCastProbe {
	ReentrantCastProbe(DatabaseInstance &db_p, Connection &writer_p, shared_ptr<RowGroupSegmentTree> row_groups_p)
	    : db(db_p), writer(writer_p), row_groups(std::move(row_groups_p)) {
	}
	~ReentrantCastProbe() {
		if (commit.valid()) {
			commit.wait();
		}
		if (nested.joinable()) {
			nested.join();
		}
	}

	DatabaseInstance &db;
	Connection &writer;
	shared_ptr<RowGroupSegmentTree> row_groups;
	std::future<void> commit;
	std::thread nested;
	atomic<bool> cast_started {false};
	atomic<bool> nested_finished {false};
	atomic<bool> nested_succeeded {false};
	bool saw_revert = false;
	bool nested_blocked = false;
	string commit_error;
};

struct ReentrantCastData : BoundCastData {
	explicit ReentrantCastData(ReentrantCastProbe *probe_p) : probe(probe_p) {
	}

	unique_ptr<BoundCastData> Copy() const override {
		return make_uniq<ReentrantCastData>(probe);
	}

	ReentrantCastProbe *probe;
};

static thread_local ReentrantCastProbe *active_cast_probe;

static bool ReentrantSmallintToVarchar(Vector &source, Vector &result, idx_t count, CastParameters &parameters) {
	auto &probe = *parameters.cast_data->Cast<ReentrantCastData>().probe;
	if (!probe.cast_started.exchange(true)) {
		probe.commit = std::async(std::launch::async, [&probe]() {
			try {
				probe.writer.Commit();
			} catch (const std::exception &ex) {
				probe.commit_error = ex.what();
			}
		});
		const auto revert_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
		while (probe.row_groups->reverted_end == DConstants::INVALID_INDEX &&
		       std::chrono::steady_clock::now() < revert_deadline) {
			std::this_thread::yield();
		}
		probe.saw_revert = probe.row_groups->reverted_end != DConstants::INVALID_INDEX;
		probe.nested = std::thread([&probe]() {
			try {
				Connection nested(probe.db);
				auto query = nested.Query("SELECT x FROM u");
				probe.nested_succeeded = !query->HasError();
			} catch (...) {
			}
			probe.nested_finished = true;
		});
		const auto nested_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
		while (!probe.nested_finished && std::chrono::steady_clock::now() < nested_deadline) {
			std::this_thread::yield();
		}
		probe.nested_blocked = !probe.nested_finished;
	}
	auto values = source.Values<int16_t>();
	auto writer = FlatVector::Writer<string_t>(result, count);
	for (auto value : values) {
		if (!value.IsValid()) {
			writer.WriteNull();
			continue;
		}
		auto text = to_string(value.GetValue());
		writer.WriteValue(string_t(text));
	}
	return true;
}

static BoundCastInfo BindReentrantSmallintToVarcharCast(BindCastInput &, const LogicalType &, const LogicalType &) {
	D_ASSERT(active_cast_probe);
	return BoundCastInfo(ReentrantSmallintToVarchar, make_uniq<ReentrantCastData>(active_cast_probe));
}

} // namespace

TEST_CASE("Scans and fetches skip a reverted append", "[storage]") {
	const idx_t offset = GENERATE(1U, STANDARD_VECTOR_SIZE, STANDARD_VECTOR_SIZE + 1);
	const bool conflict = GENERATE(false, true);
	const bool prepare_only = GENERATE(false, true);
	const bool regrow = GENERATE(false, true);
	DuckDB db(nullptr);
	Connection writer(db), reader(db);
	// One BIGINT fills the first segment. Skipping the nested columns also reads their list offsets.
	REQUIRE_NO_FAIL(writer.Query("SET initial_column_segment_size = 8"));
	const string rows = "SELECT i, [i] AS l, map([i], [i]) AS m, {'a': [i]} AS s FROM ";
	REQUIRE_NO_FAIL(writer.Query("CREATE TABLE t AS " + rows + "range(" + to_string(offset) + ") r(i)"));
	const idx_t append_count = offset == 1 ? 2 * STANDARD_VECTOR_SIZE : 1;
	const auto insert = "INSERT INTO t " + rows + "range(-" + to_string(append_count) + ", 0) r(i)";
	auto &storage = StartAppend(reader, writer, insert);
	auto &tx = DuckTransaction::Get(*reader.context, storage.GetAttached());
	auto group = storage.GetRowGroupCollection()->GetRowGroup(0);
	REQUIRE(group->count == offset + append_count);

	TableScanState scan;
	storage.InitializeScan(*reader.context, tx, scan,
	                       {StorageIndex(0), StorageIndex(1), StorageIndex(2), StorageIndex(3)});
	DataChunk result;
	result.Initialize(Allocator::DefaultAllocator(), storage.GetTypes());
	REQUIRE(group->PrepareScan(TransactionData(tx), scan.table_state));
	if (!prepare_only) {
		storage.Scan(tx, result, scan);
		REQUIRE(result.size() == MinValue<idx_t>(offset, STANDARD_VECTOR_SIZE));
	}
	weak_ptr<ColumnSegment> segment = scan.table_state.column_scans[0].current->ReferenceNode();
	FailCommit(writer, conflict);
	REQUIRE(group->count == offset);
	REQUIRE_FALSE(segment.expired());

	// A checkpoint can compress insert IDs while the reader still holds the row IDs.
	group->CompressVersionInfo(tx.GetSnapshotView().visibility_bound);
	const idx_t offsets[] = {offset, 0, offset - 1, offset, 0};
	SelectionVector batch(5);
	REQUIRE(group->Fetch(tx, offsets, 5, batch) == 3);
	CHECK(batch.get_index(0) == 1);
	CHECK(batch.get_index(1) == 2);
	CHECK(batch.get_index(2) == 4);

	if (regrow) {
		REQUIRE_NO_FAIL(writer.Query(insert));
		REQUIRE(group->count == offset + append_count);
		group->CompressVersionInfo(tx.GetSnapshotView().visibility_bound);
		CHECK(group->Fetch(tx, offsets, 1, batch) == 0);
	}

	// The old scan must stop at the rollback point even after row ID reuse.
	idx_t scanned = result.size();
	CHECK(scan.table_state.RemainingAssignmentRows() == offset - scanned);
	do {
		result.Reset();
		storage.Scan(tx, result, scan);
		scanned += result.size();
	} while (result.size());
	CHECK(scanned == offset);
	CHECK(scan.RowsScanned() == offset);
	CHECK(scan.table_state.vector_index == (offset + STANDARD_VECTOR_SIZE - 1) / STANDARD_VECTOR_SIZE);

	// A newer snapshot must not keep the detached segment alive.
	writer.BeginTransaction();
	if (regrow) {
		auto replacement = writer.Query("SELECT min(rowid) FROM t WHERE i < 0");
		REQUIRE(CHECK_COLUMN(replacement, 0, {Value::BIGINT(offset)}));
	}
	reader.Commit();
	CHECK(segment.expired() == (!prepare_only && offset == 1));
	writer.Commit();
}

TEST_CASE("ALTER copies share the scan lock with reverted appends", "[storage]") {
	DuckDB db(nullptr);
	Connection reader(db), alter(db), writer(db);
	REQUIRE_NO_FAIL(reader.Query("SET initial_column_segment_size = 8"));
	REQUIRE_NO_FAIL(reader.Query("CREATE TABLE t AS SELECT range::BIGINT i, [range] l FROM range(10)"));
	REQUIRE_NO_FAIL(reader.Query("BEGIN TRANSACTION"));
	REQUIRE_NO_FAIL(reader.Query("SELECT count(*) FROM t"));
	auto &old_table =
	    Catalog::GetEntry<TableCatalogEntry>(*reader.context, QualifiedName(INVALID_CATALOG, DEFAULT_SCHEMA, "t"));
	auto old_collection = old_table.GetStorage().GetRowGroupCollection();
	auto old_row_groups = old_collection->GetRowGroups();
	auto old_group = old_row_groups->GetSegment(0)->ReferenceNode();

	REQUIRE_NO_FAIL(alter.Query("ALTER TABLE t ADD COLUMN j INTEGER"));
	writer.BeginTransaction();
	auto &new_table =
	    Catalog::GetEntry<TableCatalogEntry>(*writer.context, QualifiedName(INVALID_CATALOG, DEFAULT_SCHEMA, "t"));
	auto &storage = new_table.GetStorage();
	auto new_group = storage.GetRowGroupCollection()->GetRowGroups()->GetSegment(0)->ReferenceNode();
	CHECK(&old_group->GetScanLock() == &new_group->GetScanLock());

	REQUIRE_NO_FAIL(writer.Query("INSERT INTO t (i, l) SELECT range + 10, [range + 10] FROM range(5000)"));
	LocalStorage::Get(*writer.context, new_table.catalog).Commit(writer.context->GetContext(), nullptr);
	auto new_row_groups = storage.GetRowGroupCollection()->GetRowGroups();
	REQUIRE_NO_FAIL(writer.Query("SET debug_force_commit_failure = true"));
	string commit_error;
	std::future<void> commit;
	{
		annotated_shared_lock guard(old_group->GetScanLock());
		commit = std::async(std::launch::async, [&]() {
			try {
				writer.Commit();
			} catch (const std::exception &ex) {
				commit_error = ex.what();
			}
		});
		const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
		while (new_row_groups->reverted_end == DConstants::INVALID_INDEX &&
		       std::chrono::steady_clock::now() < deadline) {
			std::this_thread::yield();
		}
		CHECK(new_row_groups->reverted_end == 10);
		CHECK(commit.wait_for(std::chrono::milliseconds(50)) == std::future_status::timeout);
	}
	commit.get();
	CHECK(commit_error.find("Forced commit failure") != string::npos);
	CHECK(new_group->count == 10);
	REQUIRE_NO_FAIL(writer.Query("SET debug_force_commit_failure = false"));
	reader.Rollback();
}

TEST_CASE("Read-ahead and deferred scans stop at a reverted append", "[storage]") {
	auto path = TestCreatePath("reverted_scan_io.db");
	DeleteDatabase(path);
	DuckDB db(path);
	Connection writer(db), reader(db);
	REQUIRE_NO_FAIL(writer.Query("SET storage_block_prefetch = 'always_prefetch'"));
	REQUIRE_NO_FAIL(writer.Query("SET initial_column_segment_size = 8"));
	REQUIRE_NO_FAIL(writer.Query("CREATE TABLE t AS SELECT 0::BIGINT AS i"));
	REQUIRE_NO_FAIL(reader.Query("PRAGMA verify_parallelism"));
	auto &storage =
	    StartAppend(reader, writer, "INSERT INTO t SELECT 1 FROM range(" + to_string(2 * STANDARD_VECTOR_SIZE) + ")");
	auto &tx = DuckTransaction::Get(*reader.context, storage.GetAttached());

	// The first segment rejects i = 1, so read-ahead would look up the next one.
	ParallelTableScanState parallel;
	storage.InitializeParallelScan(*reader.context, parallel, {ColumnIndex(0)});
	TableFilterSet filters;
	filters.PushFilter(ProjectionIndex(0),
	                   ExpressionFilter::CreateComparisonFilter(ExpressionType::COMPARE_EQUAL, Value::BIGINT(1)));
	TableScanState first, second;
	first.Initialize({StorageIndex(0)}, *reader.context, filters);
	REQUIRE(storage.NextParallelScan(*reader.context, parallel, first).IsValid());
	REQUIRE(first.table_state.GetRowGroup()->GetNode().PrepareScan(TransactionData(tx), first.table_state));

	// With verify_parallelism the second claim starts in the appended rows.
	second.Initialize({StorageIndex(0)}, *reader.context);
	REQUIRE(storage.NextParallelScan(*reader.context, parallel, second, false).IsValid());
	REQUIRE(second.table_state.vector_index == 1);

	FailCommit(writer, false);
	vector<unique_ptr<AsyncTask>> tasks;
	CHECK_NOTHROW(first.table_state.PrepareScanIO(tx, tasks, true));
	REQUIRE_NOTHROW(second.InitializeColumnScans());
	CHECK(second.table_state.RemainingAssignmentRows() == 0);
	CHECK_FALSE(second.table_state.PrepareScanIO(tx, tasks));
	CHECK_FALSE(storage.NextParallelScan(*reader.context, parallel, second, false).IsValid());
	reader.Commit();
}

#ifndef DUCKDB_NO_THREADS
TEST_CASE("A pushed-down filter can wait for a reverted append", "[storage]") {
	DuckDB db(nullptr);
	Connection writer(db), reader(db);

	// Bound the wait so holding a scan lock across the filter fails the test without hanging it.
	std::future<void> commit;
	bool rollback_finished = false;
	auto wait_for_revert = [&](DataChunk &args, ExpressionState &, Vector &result) {
		commit = std::async(std::launch::async, [&] { writer.Commit(); });
		rollback_finished = commit.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
		result.Reference(args.data[0]);
	};
	CreateScalarFunctionInfo info(
	    ScalarFunction("wait_for_revert", {LogicalType::BOOLEAN}, LogicalType::BOOLEAN, wait_for_revert));
	reader.context->RegisterFunction(info);
	REQUIRE_NO_FAIL(writer.Query("CREATE TABLE t AS SELECT true AS b, [42] AS l"));
	auto &storage = StartAppend(reader, writer, "INSERT INTO t VALUES (false, [99])");
	auto group = storage.GetRowGroupCollection()->GetRowGroup(0);
	REQUIRE(group->count == 2);
	REQUIRE_NO_FAIL(writer.Query("SET debug_force_commit_failure = true"));

	const string sql = "SELECT l[1] FROM t WHERE wait_for_revert(b)";
	auto plan = reader.Query("EXPLAIN " + sql);
	REQUIRE_NO_FAIL(*plan);
	REQUIRE_THAT(plan->ToString(), Catch::Contains("Filters: wait_for_revert(b)"));
	REQUIRE_FALSE(commit.valid());
	auto result = reader.Query(sql);
	REQUIRE(CHECK_COLUMN(result, 0, {42}));
	REQUIRE(result->RowCount() == 1);
	REQUIRE(commit.valid());
	CHECK(rollback_finished);
	REQUIRE_THROWS_WITH(commit.get(), Catch::Contains("Forced commit failure"));
	REQUIRE_NO_FAIL(writer.Query("SET debug_force_commit_failure = false"));
	CHECK(group->count == 1);
	reader.Commit();
}

TEST_CASE("A pushed-down custom cast can query during a reverted append", "[storage]") {
	DuckDB db(nullptr);
	Connection writer(db), reader(db);
	REQUIRE_NO_FAIL(reader.Query("SET threads = 1"));
	REQUIRE_NO_FAIL(writer.Query("CREATE TABLE t AS SELECT {'a': range::SMALLINT} AS s FROM range(10)"));
	REQUIRE_NO_FAIL(writer.Query("CREATE TABLE u AS SELECT 42 AS x"));
	auto &storage = StartAppend(reader, writer, "INSERT INTO t SELECT {'a': range::SMALLINT} FROM range(5000)");
	auto row_groups = storage.GetRowGroupCollection()->GetRowGroups();
	REQUIRE_NO_FAIL(writer.Query("SET debug_force_commit_failure = true"));

	ReentrantCastProbe probe(DatabaseInstance::GetDatabase(*writer.context), writer, row_groups);
	CastFunctionSet::Get(*reader.context)
	    .RegisterCastFunction(LogicalType::SMALLINT, LogicalType::VARCHAR, BindReentrantSmallintToVarcharCast);
	const string sql = "SELECT count(*), max(v) FROM (SELECT CAST(s.a AS VARCHAR) AS v FROM t)";
	active_cast_probe = &probe;
	auto plan = reader.Query("EXPLAIN " + sql);
	active_cast_probe = nullptr;
	REQUIRE_NO_FAIL(*plan);
	REQUIRE_THAT(plan->ToString(), Catch::Contains("Projections: s.a"));

	active_cast_probe = &probe;
	auto result = reader.Query(sql);
	active_cast_probe = nullptr;
	if (probe.commit.valid()) {
		probe.commit.get();
	}
	if (probe.nested.joinable()) {
		probe.nested.join();
	}
	REQUIRE_NO_FAIL(*result);
	CHECK(result->RowCount() == 1);
	CHECK(CHECK_COLUMN(result, 0, {Value::BIGINT(10)}));
	CHECK(CHECK_COLUMN(result, 1, {Value("9")}));
	CHECK(probe.cast_started);
	CHECK(probe.saw_revert);
	CHECK_FALSE(probe.nested_blocked);
	CHECK_FALSE(probe.commit_error.empty());
	CHECK(probe.nested_finished);
	CHECK(probe.nested_succeeded);
	CHECK(probe.commit_error.find("Forced commit failure") != string::npos);
	REQUIRE_NO_FAIL(writer.Query("SET debug_force_commit_failure = false"));
	reader.Commit();
}
#endif

TEST_CASE("Test that reverting an append to a row in a gap of the column segment tree reports corruption",
          "[storage]") {
	DuckDB db(nullptr);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE t (i INTEGER)"));
	REQUIRE_NO_FAIL(con.Query("INSERT INTO t SELECT range FROM range(100)"));

	REQUIRE_NO_FAIL(con.Query("BEGIN TRANSACTION"));
	auto &table =
	    Catalog::GetEntry<TableCatalogEntry>(*con.context, QualifiedName(INVALID_CATALOG, DEFAULT_SCHEMA, "t"))
	        .Cast<DuckTableEntry>();
	auto &column = table.GetStorage().GetRowGroupCollection()->GetRowGroup(0)->GetRawColumnData(0);
	auto end = AppendSegmentAfterGap(*con.context, column);
	REQUIRE(end == 100);

	// the row lies in the gap before the appended segment
	REQUIRE_THROWS_WITH(column.RevertAppend(UnsafeNumericCast<row_t>(end)), Catch::Contains("Corrupted segment tree"));
	{
		auto &segment_tree = column.GetSegmentTree();
		auto lock = segment_tree.Lock();
		REQUIRE(segment_tree.GetSegmentCount(lock) == 2);
		idx_t segment_index;
		REQUIRE(!segment_tree.TryGetSegmentIndex(lock, end, segment_index));
		REQUIRE_THROWS_WITH(segment_tree.GetSegmentIndex(lock, end), Catch::Contains("Corrupted segment tree"));
	}
	REQUIRE(column.count == 100);
	REQUIRE_NO_FAIL(con.Query("ROLLBACK"));
}
