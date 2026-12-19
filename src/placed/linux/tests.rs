use super::*;
use crate::{DomainKey, Exec, PerfClass};

fn request(participants: usize, bytes: usize) -> PlacedRequest {
    PlacedRequest {
        participants,
        bytes,
    }
}

fn place(node: NodeKey) -> ParticipantPlace {
    ParticipantPlace {
        node,
        domain: DomainKey::UNKNOWN,
        domain_rank: 0,
        domain_width: 1,
        perf_class: PerfClass::UNKNOWN,
    }
}

#[test]
fn checked_plan() {
    let a = NodeKey::from_index(0);
    let b = NodeKey::from_index(1);
    let parent = [place(b), place(a), place(a), place(b), place(a)];
    let places = &parent[1..];
    let requests = [request(2, 6144), request(1, 0), request(1, 128)];
    assert_eq!(
        plan(places, &requests, 4096, 12288),
        Ok(vec![(a, 8192), (b, 0), (a, 4096)])
    );
    assert_eq!(
        plan(places, &requests, 4096, 12287),
        Err(CapExceeded {
            required: 12288,
            allowed: 12287
        })
    );
    assert_eq!(
        plan(places, &requests[..2], 4096, usize::MAX),
        Err(IncompleteCoverage {
            covered: 3,
            size: 4
        })
    );
    assert_eq!(
        plan(places, &[request(0, 0)], 4096, 0),
        Err(InvalidShare { index: 0 })
    );
    assert_eq!(
        plan(places, &[request(5, 0)], 4096, 0),
        Err(InvalidShare { index: 0 })
    );
    assert_eq!(
        plan(places, &[request(3, 0)], 4096, 0),
        Err(MixedNodes { index: 0 })
    );
    assert_eq!(
        plan(&[place(NodeKey::UNKNOWN)], &[request(1, 0)], 4096, 0),
        Err(UnknownNode { index: 0 })
    );
    assert_eq!(
        plan(places, &[request(1, 0), request(usize::MAX, 0)], 4096, 0),
        Err(Overflow { index: 1 })
    );
    for bytes in [isize::MAX as usize, isize::MAX as usize + 1] {
        assert_eq!(
            plan(&places[..1], &[request(1, bytes)], 4096, usize::MAX),
            Err(InvalidLength { index: 0 })
        );
    }
    assert_eq!(
        plan(
            &[place(a); 3],
            &[request(1, isize::MAX as usize); 3],
            1,
            usize::MAX
        ),
        Err(Overflow { index: 2 })
    );
}

#[test]
fn requires_persistent_team() {
    Exec::serial()
        .team(|mut t| assert!(matches!(t.allocate_placed(&[], 0), Err(UnavailableTeam))))
        .unwrap();
}

#[cfg(feature = "parallel")]
#[test]
fn public_allocator_on_a_placed_leader() {
    use crate::{Pool, ProcBind};
    let page = trusted_page_size().unwrap();
    let team = Pool::builder()
        .threads(1)
        .proc_bind(&[ProcBind::Close])
        .build()
        .unwrap()
        .into_team(1)
        .unwrap();
    team.exec(1)
        .team(|mut t| {
            let node = t.places()[0].node;
            if node.is_unknown() {
                assert!(matches!(
                    t.allocate_placed(&[request(1, 7)], page),
                    Err(UnknownNode { index: 0 })
                ));
                return;
            }
            let buf = t
                .allocate_placed(&[request(1, 7)], page)
                .unwrap()
                .pop()
                .unwrap();
            assert_eq!(buf.node(), node);
            assert_eq!(buf.mapped_bytes(), page);
            assert_eq!(buf.as_bytes(), &[0; 7]);
        })
        .unwrap();
}

#[cfg(feature = "parallel")]
#[test]
fn sections_and_ownership() {
    use crate::{Pool, ProcBind};
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    let page = trusted_page_size().unwrap();
    let mut team = Pool::builder()
        .threads(4)
        .topology(crate::places::tests::xeon_llc_is_node())
        .acquire_timeout(std::time::Duration::from_secs(10))
        .build()
        .unwrap()
        .into_team(4)
        .unwrap();
    let mut buffers = team
        .exec(4)
        .team(|t| {
            let mut t = t.placed_on(&[0, 1, 2, 3], ProcBind::Close);
            let requests = [request(2, 2 * page + 1), request(1, 7), request(1, 0)];
            let released = Arc::new(AtomicUsize::new(0));
            let mapping = |len| {
                let mut m = Mapping::new(len)?;
                m.releases = Some(Arc::clone(&released));
                Some(m)
            };
            for index in 0..2 {
                let mut acquired = 0;
                let result = allocate_with(
                    &mut t,
                    &requests,
                    page,
                    4 * page,
                    |len| {
                        if acquired == index {
                            return None;
                        }
                        acquired += 1;
                        mapping(len)
                    },
                    |_, _, _, _| unreachable!(),
                );
                assert!(matches!(result, Err(MappingFailed { index: i }) if i == index));
                assert_eq!(released.swap(0, Ordering::SeqCst), acquired);
            }
            let fail = allocate_with(
                &mut t,
                &requests,
                page,
                4 * page,
                mapping,
                |rank, _, _, _| rank == 1,
            );
            assert!(matches!(fail, Err(WriterPlacement { participant: 0 })));
            assert_eq!(released.swap(0, Ordering::SeqCst), 2);
            let completed = AtomicUsize::new(0);
            let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = allocate_with(
                    &mut t,
                    &requests,
                    page,
                    4 * page,
                    mapping,
                    |rank, _, _, chunk| {
                        if rank == 0 {
                            panic!("injected writer panic");
                        }
                        assert_eq!(released.load(Ordering::SeqCst), 0);
                        chunk[0] = 42;
                        completed.fetch_add(1, Ordering::SeqCst);
                        true
                    },
                );
            }));
            assert!(panic.is_err());
            assert_eq!(completed.load(Ordering::SeqCst), 2);
            assert_eq!(released.load(Ordering::SeqCst), 2);
            let leader = std::thread::current().id();
            let result = allocate_with(
                &mut t,
                &requests,
                page,
                4 * page,
                Mapping::new,
                |rank, _, _, chunk| {
                    assert_eq!(std::thread::current().id() == leader, rank == 0);
                    for bytes in chunk.chunks_exact_mut(page) {
                        bytes[0] = rank as u8 + 1;
                    }
                    true
                },
            )
            .unwrap();
            assert_eq!(
                result
                    .iter()
                    .map(PlacedBytes::mapped_bytes)
                    .collect::<Vec<_>>(),
                [3 * page, page, 0]
            );
            assert_eq!(result[0].node(), t.places()[0].node);
            assert_eq!(result[1].node(), t.places()[2].node);
            assert_eq!(result[2].node(), t.places()[3].node);
            let idle = t.allocate_placed(&[request(4, 0)], 0).unwrap();
            assert!(idle[0].as_bytes().is_empty());
            t.run(|_, _| {});
            result
        })
        .unwrap();
    team.clear_workspace();
    drop(team);
    std::thread::spawn(move || {
        assert_eq!(buffers[0].as_bytes().len(), 2 * page + 1);
        assert_eq!(buffers[0].as_bytes().as_ptr().align_offset(page), 0);
        assert_eq!(
            buffers[0]
                .as_bytes()
                .iter()
                .step_by(page)
                .copied()
                .collect::<Vec<_>>(),
            [1, 1, 2]
        );
        assert_eq!(buffers[1].as_bytes(), &[3, 0, 0, 0, 0, 0, 0]);
        buffers[1].as_bytes_mut()[1] = 8;
        assert_eq!(buffers[1].as_bytes()[1], 8);
    })
    .join()
    .unwrap();
}
