#![allow(clippy::expect_used, clippy::unwrap_used)]

use rustls_pki_types::PrivateKeyDer;
use rustls_pki_types::pem::PemObject;

use super::*;

// The RSA identities the refusal tests write must reach a server as the
// encodings they claim: a PEM the server misreads would refuse for the wrong
// reason.
#[test]
fn rsa_key_pems_parse_as_their_encodings() {
    let key = rsa_key();
    assert!(matches!(
        PrivateKeyDer::from_pem_slice(key.pkcs1_pem().as_bytes()).expect("PKCS#1 PEM"),
        PrivateKeyDer::Pkcs1(_)
    ));
    match PrivateKeyDer::from_pem_slice(key.pkcs8_pem().as_bytes()).expect("PKCS#8 PEM") {
        PrivateKeyDer::Pkcs8(der) => assert_eq!(der.secret_pkcs8_der(), key.pkcs8.as_slice()),
        other => panic!("PKCS#8 PEM parsed as {other:?}"),
    }
}

// An answer cut short by a closed connection must not pass as a response.
#[test]
fn only_an_answer_complete_by_its_framing_is_complete() {
    let head = "HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\n";
    assert!(complete(format!("{head}body").as_bytes()));
    assert!(!complete(format!("{head}bo").as_bytes()));
    assert!(!complete(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n"));
    let chunked = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nbody\r\n";
    assert!(!complete(chunked.as_bytes()));
    assert!(complete(format!("{chunked}0\r\n\r\n").as_bytes()));
    assert!(!complete(b"HTTP/1.1 200 OK\r\n\r\nno framing"));
}
