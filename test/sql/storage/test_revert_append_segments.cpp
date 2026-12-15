#include "catch.hpp"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/parallel/async_result.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/table/column_data.hpp"
#include "duckdb/storage/table/column_segment.hpp"
#include "duckdb/storage/table/row_group.hpp"
#include "duckdb/storage/table/row_group_collection.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/transaction/local_storage.hpp"
#include "test_helpers.hpp"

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

} // namespace

TEST_CASE("Scans and fetches skip a reverted append", "[storage]") {
	const idx_t offset = GENERATE(1U, STANDARD_VECTOR_SIZE, STANDARD_VECTOR_SIZE + 1);
	const bool conflict = GENERATE(false, true);
	DuckDB db(nullptr);
	Connection writer(db), reader(db);
	// One BIGINT fills the first segment, even with a small vector size.
	REQUIRE_NO_FAIL(writer.Query("SET initial_column_segment_size = 8"));
	REQUIRE_NO_FAIL(writer.Query("CREATE TABLE t AS FROM range(" + to_string(offset) + ")"));

	reader.BeginTransaction();
	auto &table =
	    Catalog::GetEntry<TableCatalogEntry>(*reader.context, QualifiedName(INVALID_CATALOG, DEFAULT_SCHEMA, "t"));
	auto &tx = DuckTransaction::Get(*reader.context, table.catalog);
	auto &storage = table.GetStorage();
	auto group = storage.GetRowGroupCollection()->GetRowGroup(0);

	// Run the append phase of commit before the reader fixes its scan range.
	writer.BeginTransaction();
	const idx_t append_count = offset == 1 ? STANDARD_VECTOR_SIZE : 1;
	REQUIRE_NO_FAIL(writer.Query("INSERT INTO t FROM range(" + to_string(append_count) + ")"));
	LocalStorage::Get(*writer.context, table.catalog).Commit(writer.context->GetContext(), nullptr);
	REQUIRE(group->count == offset + append_count);

	TableScanState scan;
	storage.InitializeScan(*reader.context, tx, scan, {StorageIndex(0)});
	DataChunk result;
	result.Initialize(Allocator::DefaultAllocator(), storage.GetTypes());
	storage.Scan(tx, result, scan);
	const auto first_count = MinValue<idx_t>(offset, STANDARD_VECTOR_SIZE);
	REQUIRE(result.size() == first_count);
	// With one committed row the scan now points into a segment created by the append.
	weak_ptr<ColumnSegment> segment = scan.table_state.column_scans[0].current->ReferenceNode();

	if (conflict) {
		// A catalog conflict aborts the commit before the append gets a commit ID.
		Connection other(db);
		REQUIRE_NO_FAIL(other.Query("COMMENT ON TABLE t IS 'x'"));
		REQUIRE_THROWS_WITH(writer.Commit(), Catch::Contains("another transaction has"));
	} else {
		REQUIRE_NO_FAIL(writer.Query("SET debug_force_commit_failure = true"));
		REQUIRE_THROWS_WITH(writer.Commit(), Catch::Contains("Forced commit failure"));
		REQUIRE_NO_FAIL(writer.Query("SET debug_force_commit_failure = false"));
	}
	REQUIRE(group->count == offset);
	REQUIRE_FALSE(segment.expired());

	// A checkpoint can compress insert IDs while the reader still holds the row ID.
	group->CompressVersionInfo(tx.GetSnapshotView().visibility_bound);
	result.Reset();
	storage.Scan(tx, result, scan);
	CHECK(result.size() == offset - first_count);

	const idx_t offsets[] = {offset, 0, offset - 1, offset, 0};
	SelectionVector batch(5);
	REQUIRE(group->Fetch(tx, offsets, 5, batch) == 3);
	REQUIRE(batch.get_index(0) == 1);
	REQUIRE(batch.get_index(1) == 2);
	REQUIRE(batch.get_index(2) == 4);

	// Reusing the row ID must not make the replacement visible to the old snapshot.
	REQUIRE_NO_FAIL(writer.Query("INSERT INTO t VALUES (-1)"));
	group->CompressVersionInfo(tx.GetSnapshotView().visibility_bound);
	REQUIRE(group->Fetch(tx, offsets, 1, batch) == 0);

	// A newer snapshot sees the replacement and does not keep the reverted tail alive.
	writer.BeginTransaction();
	auto rows = writer.Query("SELECT rowid FROM t WHERE range = -1");
	REQUIRE(CHECK_COLUMN(rows, 0, {Value::BIGINT(offset)}));
	reader.Commit();
	CHECK(segment.expired() == (offset == 1));
	writer.Commit();
}

TEST_CASE("A stale scan stops at a reverted append to a nested column", "[storage]") {
	const bool conflict = GENERATE(false, true);
	const bool prepared = GENERATE(false, true);
	const string nested_value = GENERATE(string("[range]"), string("map([range], [range])"), string("{'a': [range]}"));
	DuckDB db(nullptr);
	Connection writer(db), reader(db);
	REQUIRE_NO_FAIL(writer.Query("SET initial_column_segment_size = 8"));
	REQUIRE_NO_FAIL(writer.Query("CREATE TABLE t AS SELECT " + nested_value + " AS l FROM range(1)"));

	reader.BeginTransaction();
	auto &table =
	    Catalog::GetEntry<TableCatalogEntry>(*reader.context, QualifiedName(INVALID_CATALOG, DEFAULT_SCHEMA, "t"));
	auto &tx = DuckTransaction::Get(*reader.context, table.catalog);
	auto &storage = table.GetStorage();
	auto group = storage.GetRowGroupCollection()->GetRowGroup(0);

	writer.BeginTransaction();
	REQUIRE_NO_FAIL(writer.Query("INSERT INTO t SELECT " + nested_value + " FROM range(5000)"));
	LocalStorage::Get(*writer.context, table.catalog).Commit(writer.context->GetContext(), nullptr);
	REQUIRE(group->count == 5001);

	TableScanState scan;
	TableScanState scan_after_regrowth;
	storage.InitializeScan(*reader.context, tx, scan, {StorageIndex(0)});
	storage.InitializeScan(*reader.context, tx, scan_after_regrowth, {StorageIndex(0)});
	DataChunk result;
	result.Initialize(Allocator::DefaultAllocator(), storage.GetTypes());
	if (prepared) {
		vector<unique_ptr<AsyncTask>> tasks;
		REQUIRE(scan.table_state.PrepareScanIO(tx, tasks));
		REQUIRE(tasks.empty());
	} else {
		storage.Scan(tx, result, scan);
		REQUIRE(result.size() == 1);
	}
	result.Reset();
	storage.Scan(tx, result, scan_after_regrowth);
	REQUIRE(result.size() == 1);

	if (conflict) {
		Connection other(db);
		REQUIRE_NO_FAIL(other.Query("COMMENT ON TABLE t IS 'x'"));
		REQUIRE_THROWS_WITH(writer.Commit(), Catch::Contains("another transaction has"));
	} else {
		REQUIRE_NO_FAIL(writer.Query("SET debug_force_commit_failure = true"));
		REQUIRE_THROWS_WITH(writer.Commit(), Catch::Contains("Forced commit failure"));
		REQUIRE_NO_FAIL(writer.Query("SET debug_force_commit_failure = false"));
	}
	REQUIRE(group->count == 1);

	result.Reset();
	if (prepared) {
		CHECK_NOTHROW(scan.table_state.ProcessPreparedScan(tx, result));
		CHECK(result.size() == 0);
		vector<unique_ptr<AsyncTask>> tasks;
		REQUIRE(scan.table_state.PrepareScanIO(tx, tasks));
		CHECK(tasks.empty());
		result.Reset();
		CHECK_NOTHROW(scan.table_state.ProcessPreparedScan(tx, result));
		CHECK(result.size() == 1);
	} else {
		CHECK_NOTHROW(storage.Scan(tx, result, scan));
		CHECK(result.size() == 0);
	}

	writer.BeginTransaction();
	REQUIRE_NO_FAIL(writer.Query("INSERT INTO t SELECT " + nested_value + " FROM range(5000)"));
	LocalStorage::Get(*writer.context, table.catalog).Commit(writer.context->GetContext(), nullptr);
	REQUIRE(group->count == 5001);
	result.Reset();
	const auto scan_offset = scan_after_regrowth.table_state.column_scans[0].offset_in_column;
	CHECK_NOTHROW(storage.Scan(tx, result, scan_after_regrowth));
	CHECK(result.size() == 0);
	CHECK(scan_after_regrowth.table_state.column_scans[0].offset_in_column == scan_offset);
	reader.Commit();
	writer.Rollback();
}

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
