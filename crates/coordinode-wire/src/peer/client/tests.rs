use rcgen::DnType;
use rustls::pki_types::UnixTime;
use sha2::Sha256;

use super::super::der::name_rfc4514;
use super::super::test_pki::{Ca, ca, client_leaf, intermediate, provider};
use super::*;

fn trusting(anchors: &[&Ca]) -> ClientTrust {
    let roots: Vec<_> = anchors.iter().map(|ca| ca.der.clone()).collect();
    ClientTrust::new(&roots, &provider()).expect("client trust")
}

/// The principal `chain` proves, verified here as on a resumed session.
fn verified(
    trust: &ClientTrust,
    chain: &[CertificateDer<'_>],
) -> Result<AuthenticatedPrincipal, ClientIdentityError> {
    trust.identify(chain, UnixTime::now(), ClientHandshake::Resumed)
}

fn expected_scope(ca: &Ca) -> String {
    format!("{CLIENT_ISSUER_PREFIX}{}", hex(&Sha256::digest(ca.spki())))
}

fn certificate_basis(leaf: &CertificateDer<'_>) -> AuthenticationBasis {
    let mut sha256 = [0u8; 32];
    sha256.copy_from_slice(&Sha256::digest(leaf.as_ref()));
    AuthenticationBasis::ClientCertificate { sha256 }
}

/// The subject is written whole and exactly: RDNs last-first, each attribute
/// as its dotted OID and the hex of its DER value, tag included. Bug
/// prevented: a subject decoded to text, which two encodings of one value
/// would share and an unknown attribute would lose.
#[test]
fn the_subject_is_every_attribute_as_oid_and_der_value_last_rdn_first() {
    let ca = ca();
    let (chain, _) = client_leaf(
        &ca,
        &[
            (DnType::OrganizationName, "Acme"),
            (DnType::CommonName, "alice"),
        ],
    );
    let id = verified(&trusting(&[&ca]), &chain).expect("a principal");
    // O=Acme is the first RDN encoded, CN=alice the last; both UTF8String.
    assert_eq!(
        &*id.principal.subject,
        "2.5.4.3=#0c05616c696365,2.5.4.10=#0c0441636d65"
    );
}

/// A multi-valued RDN keeps its attributes in encoded order, joined by `+`;
/// an arc above 127 and the joint first arc decode by X.690 §8.19.
#[test]
fn a_multi_valued_rdn_and_long_arcs_are_written_as_encoded() {
    // SEQUENCE OF SET { CN "a", 2.999.1 "b" }, SET { O "c" }
    let name = [
        0x31, 0x14, // SET, 20 bytes
        0x30, 0x08, 0x06, 0x03, 0x55, 0x04, 0x03, 0x0c, 0x01, b'a', // CN=a
        0x30, 0x08, 0x06, 0x03, 0x88, 0x37, 0x01, 0x0c, 0x01, b'b', // 2.999.1=b
        0x31, 0x0a, // SET, 10 bytes
        0x30, 0x08, 0x06, 0x03, 0x55, 0x04, 0x0a, 0x13, 0x01, b'c', // O=c
    ];
    assert_eq!(
        name_rfc4514(&name, 1024).expect("a name"),
        "2.5.4.10=#130163,2.5.4.3=#0c0161+2.999.1=#0c0162"
    );
}

/// The string is built up to the limit and refused past it, never cut: a
/// limit of exactly its length takes it, one byte less refuses it.
#[test]
fn the_name_is_refused_past_the_limit_never_cut() {
    // SET { CN "a" } gives "2.5.4.3=#0c0161", 15 bytes.
    let name = [
        0x31, 0x0a, 0x30, 0x08, 0x06, 0x03, 0x55, 0x04, 0x03, 0x0c, 0x01, b'a',
    ];
    assert_eq!(name_rfc4514(&name, 15).expect("fits"), "2.5.4.3=#0c0161");
    assert_eq!(
        name_rfc4514(&name, 14),
        Err(der::NameError::Longer { limit: 14 })
    );

    // One attribute whose OID alone, 1.2 and 600 more arcs of 1, writes out
    // past 1024 bytes before its value: refused while the OID is written.
    let der_len = |len: usize| -> Vec<u8> {
        let len = u16::try_from(len).expect("a short test length");
        [vec![0x82], len.to_be_bytes().to_vec()].concat()
    };
    let oid: Vec<u8> = std::iter::once(0x2a).chain([0x01; 600]).collect();
    let attribute = [vec![0x06], der_len(oid.len()), oid, vec![0x0c, 0x01, b'a']].concat();
    let set = [vec![0x30], der_len(attribute.len()), attribute].concat();
    let long_oid = [vec![0x31], der_len(set.len()), set].concat();
    assert_eq!(
        name_rfc4514(&long_oid, MAX_PRINCIPAL_PART_BYTES),
        Err(der::NameError::Longer {
            limit: MAX_PRINCIPAL_PART_BYTES
        })
    );

    // More RDNs than could be written in the limit are refused before they
    // are collected: 120 RDNs need at least 1199 bytes.
    let one = [
        0x31, 0x0a, 0x30, 0x08, 0x06, 0x03, 0x55, 0x04, 0x03, 0x0c, 0x01, b'a',
    ];
    let many: Vec<u8> = one.iter().copied().cycle().take(one.len() * 120).collect();
    assert_eq!(
        name_rfc4514(&many, MAX_PRINCIPAL_PART_BYTES),
        Err(der::NameError::Longer {
            limit: MAX_PRINCIPAL_PART_BYTES
        })
    );
}

/// Malformed names are refused, never written approximately: an empty RDN,
/// a truncated OID, an arc with a leading zero octet, bytes past the end.
#[test]
fn a_malformed_name_is_refused() {
    let empty_rdn = [0x31, 0x00];
    let truncated_oid = [0x31, 0x08, 0x30, 0x06, 0x06, 0x01, 0x85, 0x0c, 0x01, b'a'];
    let leading_zero = [
        0x31, 0x09, 0x30, 0x07, 0x06, 0x02, 0x80, 0x01, 0x0c, 0x01, b'a',
    ];
    let trailing = [
        0x31, 0x0a, 0x30, 0x08, 0x06, 0x03, 0x55, 0x04, 0x03, 0x0c, 0x01, b'a', 0x00,
    ];
    for (what, name) in [
        ("an empty RDN", &empty_rdn[..]),
        ("a truncated OID", &truncated_oid[..]),
        ("a leading zero arc", &leading_zero[..]),
        ("trailing bytes", &trailing[..]),
    ] {
        assert!(
            matches!(name_rfc4514(name, 1024), Err(der::NameError::Malformed(_))),
            "{what} was accepted"
        );
    }
}

/// Two clients of one CA under different subjects are two principals in the
/// same trust scope, the CA's; each basis is its own certificate's digest.
#[test]
fn two_subjects_of_one_ca_are_two_principals_of_its_scope() {
    let ca = ca();
    let trust = trusting(&[&ca]);
    let (alice, _) = client_leaf(&ca, &[(DnType::CommonName, "alice")]);
    let (bob, _) = client_leaf(&ca, &[(DnType::CommonName, "bob")]);
    let a = verified(&trust, &alice).expect("alice");
    let b = verified(&trust, &bob).expect("bob");
    assert_ne!(a.principal, b.principal);
    assert_eq!(&*a.principal.trust_scope, expected_scope(&ca));
    assert_eq!(&*b.principal.trust_scope, expected_scope(&ca));
    assert_eq!(a.basis, certificate_basis(&alice[0]));
    assert_eq!(b.basis, certificate_basis(&bob[0]));
}

/// A certificate reissued with the same encoded subject under the same
/// signing key keeps the principal and changes the basis.
#[test]
fn a_reissued_certificate_keeps_the_principal_and_changes_the_basis() {
    let ca = ca();
    let trust = trusting(&[&ca]);
    let (first, _) = client_leaf(&ca, &[(DnType::CommonName, "alice")]);
    let (renewed, _) = client_leaf(&ca, &[(DnType::CommonName, "alice")]);
    let before = verified(&trust, &first).expect("first");
    let after = verified(&trust, &renewed).expect("renewed");
    assert_eq!(before.principal, after.principal);
    assert_ne!(before.basis, after.basis);
    assert_eq!(after.basis, certificate_basis(&renewed[0]));
}

/// The same subject from two trusted CAs is two principals: the scope is
/// the signing CA's key, not the subject's text.
#[test]
fn the_same_subject_from_two_cas_is_two_principals() {
    let (one, two) = (ca(), ca());
    let trust = trusting(&[&one, &two]);
    let (a, _) = client_leaf(&one, &[(DnType::CommonName, "alice")]);
    let (b, _) = client_leaf(&two, &[(DnType::CommonName, "alice")]);
    let a = verified(&trust, &a).expect("from one");
    let b = verified(&trust, &b).expect("from two");
    assert_eq!(a.principal.subject, b.principal.subject);
    assert_ne!(a.principal.trust_scope, b.principal.trust_scope);
}

/// Under an intermediate, the scope is the CA that signed the leaf, taken
/// from the verified path, though the client sends no root: two
/// intermediates of one root issue two principals for one subject. This
/// holds after a full handshake too, under a sole anchor. Bug prevented: the
/// scope taken from the last certificate the client sent, or from the root,
/// which merges every intermediate's clients.
#[test]
fn under_an_intermediate_the_scope_is_the_ca_that_signed_the_leaf() {
    let root = ca();
    let (left, right) = (intermediate(&root), intermediate(&root));
    let trust = trusting(&[&root]);
    let mut via_left = client_leaf(&left, &[(DnType::CommonName, "alice")]).0;
    via_left.push(left.der.clone());
    let mut via_right = client_leaf(&right, &[(DnType::CommonName, "alice")]).0;
    via_right.push(right.der.clone());
    for handshake in [ClientHandshake::Resumed, ClientHandshake::VerifiedNow] {
        let a = trust
            .identify(&via_left, UnixTime::now(), handshake)
            .expect("left");
        let b = trust
            .identify(&via_right, UnixTime::now(), handshake)
            .expect("right");
        assert_eq!(&*a.principal.trust_scope, expected_scope(&left));
        assert_eq!(&*b.principal.trust_scope, expected_scope(&right));
        assert_ne!(a.principal, b.principal);
    }
}

/// A leaf sent alone after a full handshake under a sole anchor is read
/// without a second verification and gives exactly the principal the
/// verified path gives. Under two anchors the chain is verified even after
/// a full handshake: a leaf of an untrusted CA is refused.
#[test]
fn a_sole_anchor_leaf_verified_by_the_handshake_is_not_verified_again() {
    let ca = ca();
    let (alice, _) = client_leaf(&ca, &[(DnType::CommonName, "alice")]);
    let sole = trusting(&[&ca]);
    let read = sole
        .identify(&alice, UnixTime::now(), ClientHandshake::VerifiedNow)
        .expect("read");
    assert_eq!(read, verified(&sole, &alice).expect("verified"));

    let (other, stranger) = (super::super::test_pki::ca(), super::super::test_pki::ca());
    let two = trusting(&[&ca, &other]);
    let (foreign, _) = client_leaf(&stranger, &[(DnType::CommonName, "alice")]);
    assert!(matches!(
        two.identify(&foreign, UnixTime::now(), ClientHandshake::VerifiedNow),
        Err(ClientIdentityError::Chain(_))
    ));
}

/// A chain the trust does not end at, a missing chain, an empty subject
/// and a subject longer than a principal may be establish no principal, each
/// with its own error. Bug prevented: an unusable subject replaced by the
/// address or a SAN, or a long one cut down to name someone else.
#[test]
fn an_unusable_chain_or_subject_establishes_no_principal() {
    let (ca, stranger) = (ca(), super::super::test_pki::ca());
    let trust = trusting(&[&ca]);

    let (foreign, _) = client_leaf(&stranger, &[(DnType::CommonName, "alice")]);
    assert!(matches!(
        verified(&trust, &foreign),
        Err(ClientIdentityError::Chain(_))
    ));
    assert!(matches!(
        verified(&trust, &[]),
        Err(ClientIdentityError::Chain(_))
    ));

    let (nameless, _) = client_leaf(&ca, &[]);
    assert_eq!(
        verified(&trust, &nameless),
        Err(ClientIdentityError::EmptySubject)
    );

    let long = "a".repeat(600);
    let (oversized, _) = client_leaf(&ca, &[(DnType::CommonName, &long)]);
    assert_eq!(
        verified(&trust, &oversized),
        Err(ClientIdentityError::SubjectTooLong {
            limit: MAX_PRINCIPAL_PART_BYTES
        })
    );
}
