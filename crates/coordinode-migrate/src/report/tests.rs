use super::ReportCopy;

/// A report whose working-copy name is already taken refuses it and leaves
/// what is there alone. Bug prevented: the report taking a directory it did
/// not create for its copy and removing it, with everything in it, when
/// done or when the copy failed.
#[test]
fn a_report_never_takes_a_directory_it_did_not_create() {
    let dir = tempfile::tempdir().expect("tempdir");
    let data = dir.path().join("data");
    std::fs::create_dir_all(&data).expect("create");
    std::fs::write(data.join("file"), b"store").expect("a store file");
    let taken = data.join(crate::BACKUP_DIR).join("report-taken");
    std::fs::create_dir_all(&taken).expect("create");
    std::fs::write(taken.join("kept"), b"not the report's").expect("a file there");

    let copy = ReportCopy::named(&data, "report-taken");
    let refused = copy.is_err();
    drop(copy);

    assert!(refused, "the report refuses a name in use");
    assert_eq!(
        std::fs::read(taken.join("kept")).expect("still there"),
        b"not the report's"
    );
}
