use super::*;

fn r(lo: usize, hi: usize) -> Vec<usize> {
    (lo..=hi).collect()
}

fn sets(list: &[Box<[usize]>]) -> Vec<Vec<usize>> {
    list.iter().map(|s| s.to_vec()).collect()
}

fn numa(t: &Topology) -> Vec<(usize, usize, Vec<usize>)> {
    t.numa_domains()
        .iter()
        .map(|d| (d.node(), d.socket(), d.cpus().to_vec()))
        .collect()
}

fn caches(t: &Topology) -> Vec<(usize, Vec<usize>)> {
    t.cache_domains()
        .iter()
        .map(|d| (d.node(), d.cpus().to_vec()))
        .collect()
}

/// Two sockets of 4 cores x 2 hardware threads, one node and one L3 per socket
/// (core `k` of socket `s` is `{8s + k, 8s + k + 4}`).
fn xeon_llc_is_node() -> Topology {
    let cores = (0..2)
        .flat_map(|s| (0..4).map(move |k| vec![8 * s + k, 8 * s + k + 4]))
        .collect();
    Topology::from_sets(
        Some(vec![r(0, 7), r(8, 15)]),
        Some(vec![(0, r(0, 7)), (1, r(8, 15))]),
        Some(vec![r(0, 7), r(8, 15)]),
        Some(cores),
    )
    .unwrap()
}

#[test]
fn xeon_with_llc_equal_to_node() {
    let t = xeon_llc_is_node();
    assert_eq!(t.cpus(), r(0, 15).as_slice());
    assert_eq!(sets(t.sockets()), vec![r(0, 7), r(8, 15)]);
    assert_eq!(numa(&t), vec![(0, 0, r(0, 7)), (1, 1, r(8, 15))]);
    assert_eq!(caches(&t), vec![(0, r(0, 7)), (1, r(8, 15))]);
    assert_eq!(t.cores().len(), 8);
    assert_eq!(t.cores()[0].as_ref(), &[0, 4]);
    assert_eq!(t.cores()[4].as_ref(), &[8, 12]);
}

/// Two sockets of 8 cores, sub-NUMA clustering 2 (two nodes per socket), the
/// L3 reported per socket: the cache domains are cut by the nodes.
#[test]
fn xeon_snc2_cuts_the_socket_l3_by_node() {
    let t = Topology::from_sets(
        Some(vec![r(0, 7), r(8, 15)]),
        Some(vec![
            (0, r(0, 3)),
            (1, r(4, 7)),
            (2, r(8, 11)),
            (3, r(12, 15)),
        ]),
        Some(vec![r(0, 7), r(8, 15)]),
        Some((0..16).map(|c| vec![c]).collect()),
    )
    .unwrap();
    assert_eq!(sets(t.sockets()), vec![r(0, 7), r(8, 15)]);
    assert_eq!(
        numa(&t),
        vec![
            (0, 0, r(0, 3)),
            (1, 0, r(4, 7)),
            (2, 1, r(8, 11)),
            (3, 1, r(12, 15))
        ]
    );
    assert_eq!(
        caches(&t),
        vec![(0, r(0, 3)), (1, r(4, 7)), (2, r(8, 11)), (3, r(12, 15))]
    );
    assert_eq!(t.cores().len(), 16);
}

/// One socket, NPS1 (one node), 32 cores in four 8-core CCXs, SMT2 with the
/// siblings numbered `c` and `c + 32`.
#[test]
fn epyc_nps1_has_one_cache_domain_per_ccx() {
    let ccx = |i: usize| {
        let mut s = r(8 * i, 8 * i + 7);
        s.extend(r(32 + 8 * i, 32 + 8 * i + 7));
        s
    };
    // sysfs lists each shared set once per CPU: repeated sets count once.
    let llc = (0..64).map(|c| ccx((c % 32) / 8)).collect();
    let t = Topology::from_sets(
        Some(vec![r(0, 63)]),
        Some(vec![(0, r(0, 63))]),
        Some(llc),
        Some((0..32).map(|c| vec![c, c + 32]).collect()),
    )
    .unwrap();
    assert_eq!(sets(t.sockets()), vec![r(0, 63)]);
    assert_eq!(numa(&t), vec![(0, 0, r(0, 63))]);
    assert_eq!(caches(&t), (0..4).map(|i| (0, ccx(i))).collect::<Vec<_>>());
    assert_eq!(t.cores().len(), 32);
    assert_eq!(t.cores()[31].as_ref(), &[31, 63]);
}

#[test]
fn missing_levels_collapse_into_the_next_coarser_one() {
    let t = Topology::from_sets(Some(vec![r(0, 3), r(4, 7)]), None, None, None).unwrap();
    assert_eq!(numa(&t), vec![(0, 0, r(0, 3)), (1, 1, r(4, 7))]);
    assert_eq!(caches(&t), vec![(0, r(0, 3)), (1, r(4, 7))]);
    assert_eq!(t.cores().len(), 8);

    let t = Topology::from_sets(None, Some(vec![(5, r(0, 3)), (7, r(4, 7))]), None, None).unwrap();
    assert_eq!(sets(t.sockets()), vec![r(0, 7)]);
    assert_eq!(numa(&t), vec![(5, 0, r(0, 3)), (7, 0, r(4, 7))]);
    assert_eq!(caches(&t), vec![(5, r(0, 3)), (7, r(4, 7))]);
}

#[test]
fn overlapping_or_partial_levels_are_errors() {
    assert!(Topology::from_sets(
        Some(vec![r(0, 7)]),
        Some(vec![(0, r(0, 4)), (1, r(4, 7))]),
        None,
        None
    )
    .is_err());
    assert!(
        Topology::from_sets(Some(vec![r(0, 7)]), Some(vec![(0, r(0, 3))]), None, None).is_err()
    );
    assert!(Topology::from_sets(None, None, None, None).is_err());
}

#[test]
fn single_is_one_place() {
    let t = Topology::single(r(0, 3));
    assert_eq!(sets(t.sockets()), vec![r(0, 3)]);
    assert_eq!(numa(&t), vec![(0, 0, r(0, 3))]);
    assert_eq!(caches(&t), vec![(0, r(0, 3))]);
    assert_eq!(t.cores().len(), 4);
}

#[test]
fn parse_cpulist_reads_ranges_and_skips_junk() {
    assert_eq!(parse_cpulist("0-3,8,10-11\n"), vec![0, 1, 2, 3, 8, 10, 11]);
    assert_eq!(parse_cpulist("x,5,3-1"), vec![5]);
    assert_eq!(parse_cpulist(""), Vec::<usize>::new());
}

/// A fresh, empty directory under the system temp dir, removed on drop.
struct TempTree(PathBuf);

impl TempTree {
    fn new(name: &str) -> TempTree {
        let dir =
            std::env::temp_dir().join(format!("threadteam-topology-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        TempTree(dir)
    }

    fn write(&self, rel: &str, text: &str) {
        let path = self.0.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    fn remove(&self, rel: &str) {
        std::fs::remove_file(self.0.join(rel)).unwrap();
    }
}

impl Drop for TempTree {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The previous `from_sysfs` implementation, kept as the oracle for the
/// equality tests (it reads every file on every CPU).
fn reference_from_sysfs(root: &Path) -> Result<Topology, TopologyError> {
    let cpu_dirs = numbered(&root.join("cpu"), "cpu");
    let mut cpus: Vec<usize> = Vec::new();
    let mut packages: Vec<(usize, usize)> = Vec::new();
    let mut cores: Vec<Vec<usize>> = Vec::new();
    let mut caches: Vec<Vec<usize>> = Vec::new();
    let mut all_packages = true;
    let mut all_cores = true;
    let mut all_caches = true;
    let mut llc_sizes: Vec<(usize, usize)> = Vec::new();
    let mut l2_sizes: Vec<(usize, usize)> = Vec::new();
    let mut capacities: Vec<(usize, u64)> = Vec::new();
    for (cpu, dir) in &cpu_dirs {
        let topo = dir.join("topology");
        if !topo.is_dir() {
            continue;
        }
        cpus.push(*cpu);
        if let Some(bytes) = last_level_cache_bytes(dir) {
            llc_sizes.push((*cpu, bytes));
        }
        if let Some(bytes) = l2_cache_bytes(dir) {
            l2_sizes.push((*cpu, bytes));
        }
        if let Some(cap) =
            read_trimmed(&dir.join("cpu_capacity")).and_then(|s| s.parse::<u64>().ok())
        {
            capacities.push((*cpu, cap));
        }
        match read_trimmed(&topo.join("physical_package_id")).and_then(|s| s.parse().ok()) {
            Some(package) => packages.push((package, *cpu)),
            None => all_packages = false,
        }
        match read_trimmed(&topo.join("core_cpus_list"))
            .or_else(|| read_trimmed(&topo.join("thread_siblings_list")))
        {
            Some(list) => cores.push(parse_cpulist(&list)),
            None => all_cores = false,
        }
        match last_level_cache(dir) {
            Some(set) => caches.push(set),
            None => all_caches = false,
        }
    }

    let nodes: Vec<(usize, Vec<usize>)> = numbered(&root.join("node"), "node")
        .into_iter()
        .filter_map(|(id, dir)| {
            let list = read_trimmed(&dir.join("cpulist"))?;
            Some((id, parse_cpulist(&list)))
        })
        .filter(|(_, cpus)| !cpus.is_empty())
        .collect();

    if cpus.is_empty() {
        cpus = nodes.iter().flat_map(|(_, c)| c.iter().copied()).collect();
        all_packages = false;
        all_cores = false;
        all_caches = false;
    }
    if cpus.is_empty() {
        return Err(TopologyError::new(format!(
            "no CPU under {}",
            root.display()
        )));
    }

    let sockets = all_packages.then(|| {
        let mut ids: Vec<usize> = packages.iter().map(|&(p, _)| p).collect();
        ids.sort_unstable();
        ids.dedup();
        ids.iter()
            .map(|&id| {
                packages
                    .iter()
                    .filter(|&&(p, _)| p == id)
                    .map(|&(_, c)| c)
                    .collect()
            })
            .collect()
    });
    let mut topology = Topology::assemble(
        cpus,
        sockets,
        (!nodes.is_empty()).then_some(nodes),
        all_caches.then_some(caches),
        all_cores.then_some(cores),
    )?;
    let kept = |sizes: Vec<(usize, usize)>| -> Box<[(usize, usize)]> {
        sizes
            .into_iter()
            .filter(|(c, _)| topology.cpus.binary_search(c).is_ok())
            .collect()
    };
    topology.cache_bytes = kept(llc_sizes);
    topology.l2_bytes = kept(l2_sizes);
    if let Some(classes) = probe_sysfs_intel_hybrid(root, &topology.cpus)
        .or_else(|| classes_from_capacities(&topology.cpus, &capacities))
    {
        topology.set_perf_classes(classes);
    }
    Ok(topology)
}

fn assert_matches_reference(root: &Path) -> Topology {
    let new = Topology::from_sysfs(root);
    let old = reference_from_sysfs(root);
    assert_eq!(new, old);
    new.unwrap()
}

/// The 2 x 9242 sysfs tree from threadteam-rs#142, rebuilt from the issue's
/// listing (1,830 files) under `tree/system`.
fn tree_9242(name: &str) -> TempTree {
    let tree = TempTree::new(name);
    let sys = "system";
    for (node, range) in [(0, "0-23"), (1, "24-47"), (2, "48-71"), (3, "72-95")] {
        tree.write(
            &format!("{sys}/node/node{node}/cpulist"),
            &format!("{range}\n"),
        );
    }
    tree.write(&format!("{sys}/cpu/online"), "0-95\n");
    tree.write(&format!("{sys}/cpu/smt/active"), "0\n");
    for cpu in 0..96usize {
        let d = format!("{sys}/cpu/cpu{cpu}");
        let topo = format!("{d}/topology");
        let (siblings, package) = if cpu < 48 { ("0-47", 0) } else { ("48-95", 1) };
        tree.write(
            &format!("{topo}/core_siblings_list"),
            &format!("{siblings}\n"),
        );
        tree.write(
            &format!("{topo}/physical_package_id"),
            &format!("{package}\n"),
        );
        tree.write(&format!("{topo}/core_cpus_list"), &format!("{cpu}\n"));
        let base = cpu / 24 * 24;
        for (index, level, ty, size, shared) in [
            (0, 1, "Data", "32K", cpu.to_string()),
            (1, 1, "Instruction", "32K", cpu.to_string()),
            (2, 2, "Unified", "1024K", cpu.to_string()),
            (3, 3, "Unified", "36608K", format!("{base}-{}", base + 23)),
        ] {
            let idx = format!("{d}/cache/index{index}");
            tree.write(&format!("{idx}/level"), &format!("{level}\n"));
            tree.write(&format!("{idx}/type"), &format!("{ty}\n"));
            tree.write(&format!("{idx}/size"), &format!("{size}\n"));
            tree.write(&format!("{idx}/shared_cpu_list"), &format!("{shared}\n"));
        }
    }
    tree
}

/// A hybrid x86 tree: CPUs 0-3 (Core) and 4-7 (Atom) share one LLC but have
/// different L2 sizes, distinguished by `cpu_core/cpus` and `cpu_atom/cpus`.
fn hybrid_tree(name: &str) -> TempTree {
    let tree = TempTree::new(name);
    tree.write("cpu_core/cpus", "0-3\n");
    tree.write("cpu_atom/cpus", "4-7\n");
    let sys = "system";
    tree.write(&format!("{sys}/node/node0/cpulist"), "0-7\n");
    tree.write(&format!("{sys}/cpu/smt/active"), "0\n");
    for cpu in 0..8usize {
        let d = format!("{sys}/cpu/cpu{cpu}");
        let topo = format!("{d}/topology");
        tree.write(&format!("{topo}/physical_package_id"), "0\n");
        tree.write(&format!("{topo}/core_siblings_list"), "0-7\n");
        tree.write(&format!("{topo}/core_cpus_list"), &format!("{cpu}\n"));
        let l2 = if cpu < 4 { "2048K" } else { "512K" };
        for (index, level, ty, size, shared) in [
            (0, 1, "Data", "32K", cpu.to_string()),
            (1, 1, "Instruction", "32K", cpu.to_string()),
            (2, 2, "Unified", l2, cpu.to_string()),
            (3, 3, "Unified", "16384K", "0-7".to_string()),
        ] {
            let idx = format!("{d}/cache/index{index}");
            tree.write(&format!("{idx}/level"), &format!("{level}\n"));
            tree.write(&format!("{idx}/type"), &format!("{ty}\n"));
            tree.write(&format!("{idx}/size"), &format!("{size}\n"));
            tree.write(&format!("{idx}/shared_cpu_list"), &format!("{shared}\n"));
        }
    }
    tree
}

/// Eight CPUs: one package, two nodes `{0-3}` `{4-7}`, cores `{c, c + 2}`
/// inside each node, an L1d and L2 per core and an L3 per node.
fn fake_sysfs(name: &str, with_core_cpus_list: bool, with_cache: bool) -> TempTree {
    let tree = TempTree::new(name);
    tree.write("node/node0/cpulist", "0-3\n");
    tree.write("node/node1/cpulist", "4-7\n");
    tree.write("node/possible", "0-1\n");
    for cpu in 0..8 {
        let base = cpu / 4 * 4;
        let sibling = base + (cpu - base + 2) % 4;
        let core = format!("{},{}", cpu.min(sibling), cpu.max(sibling));
        let dir = format!("cpu/cpu{cpu}");
        tree.write(&format!("{dir}/topology/physical_package_id"), "0\n");
        tree.write(&format!("{dir}/topology/thread_siblings_list"), &core);
        if with_core_cpus_list {
            tree.write(&format!("{dir}/topology/core_cpus_list"), &core);
        }
        if with_cache {
            for (index, level, ty, shared) in [
                (0, 1, "Data", core.clone()),
                (1, 1, "Instruction", core.clone()),
                (2, 2, "Unified", core.clone()),
                (3, 3, "Unified", format!("{}-{}", base, base + 3)),
            ] {
                let idx = format!("{dir}/cache/index{index}");
                tree.write(&format!("{idx}/level"), &format!("{level}\n"));
                tree.write(&format!("{idx}/type"), &format!("{ty}\n"));
                tree.write(&format!("{idx}/shared_cpu_list"), &format!("{shared}\n"));
                let size = match (level, ty) {
                    (1, _) => "32K",
                    (2, _) => "1024K",
                    _ => "36M",
                };
                tree.write(&format!("{idx}/size"), &format!("{size}\n"));
            }
        }
    }
    tree.write("cpu/online", "0-7\n");
    tree
}

#[test]
fn from_sysfs_reads_a_fake_tree() {
    let tree = fake_sysfs("full", true, true);
    let t = Topology::from_sysfs(&tree.0).unwrap();
    assert_eq!(t.cpus(), r(0, 7).as_slice());
    assert_eq!(sets(t.sockets()), vec![r(0, 7)]);
    assert_eq!(numa(&t), vec![(0, 0, r(0, 3)), (1, 0, r(4, 7))]);
    assert_eq!(caches(&t), vec![(0, r(0, 3)), (1, r(4, 7))]);
    assert_eq!(
        sets(t.cores()),
        vec![vec![0, 2], vec![1, 3], vec![4, 6], vec![5, 7]]
    );
}

#[test]
fn from_sysfs_reads_the_l2_and_last_level_sizes() {
    let tree = fake_sysfs("sizes", true, true);
    let t = Topology::from_sysfs(&tree.0).unwrap();
    for cpu in 0..8 {
        assert_eq!(t.l2_bytes(CoreId::new(cpu)), Some(1 << 20));
        assert_eq!(t.cache_bytes(CoreId::new(cpu)), Some(36 << 20));
    }
    assert_eq!(t.domain_llc_bytes(0), 36 << 20);
    assert_eq!(t.domain_llc_bytes(2), 0, "no such domain");
    assert_eq!(t.max_l2_bytes(), 1 << 20);
    // A restricted topology keeps the sizes of its CPUs.
    let sub = t.restricted(&[4, 5]);
    assert_eq!(sub.l2_bytes(CoreId::new(4)), Some(1 << 20));
    assert_eq!(sub.l2_bytes(CoreId::new(0)), None);
    // Without cache directories there are no sizes.
    let tree = fake_sysfs("nosizes", true, false);
    let t = Topology::from_sysfs(&tree.0).unwrap();
    assert_eq!(
        (t.l2_bytes(CoreId::new(0)), t.cache_bytes(CoreId::new(0))),
        (None, None)
    );
}

/// A CPU's cache directory with the given `(type, size)` at levels 2, in
/// index order.
fn l2_dir(name: &str, caches: &[(&str, &str)]) -> TempTree {
    let tree = TempTree::new(name);
    for (i, (ty, size)) in caches.iter().enumerate() {
        tree.write(&format!("cache/index{i}/level"), "2\n");
        tree.write(&format!("cache/index{i}/type"), &format!("{ty}\n"));
        tree.write(&format!("cache/index{i}/size"), &format!("{size}\n"));
    }
    tree
}

#[test]
fn the_l2_prefers_the_unified_cache_whatever_the_index_order() {
    let a = l2_dir("l2-data-first", &[("Data", "256K"), ("Unified", "2048K")]);
    assert_eq!(l2_cache_bytes(&a.0), Some(2 << 20));
    assert_eq!(walk_cache(&a.0).l2_bytes, Some(2 << 20));
    let b = l2_dir(
        "l2-unified-first",
        &[("Unified", "2048K"), ("Data", "256K")],
    );
    assert_eq!(l2_cache_bytes(&b.0), Some(2 << 20));
    assert_eq!(walk_cache(&b.0).l2_bytes, Some(2 << 20));
    let c = l2_dir("l2-data-only", &[("Instruction", "64K"), ("Data", "256K")]);
    assert_eq!(l2_cache_bytes(&c.0), Some(256 << 10));
    assert_eq!(walk_cache(&c.0).l2_bytes, Some(256 << 10));
    // Equal preference: the later index wins, in both the old helper and the
    // production walk.
    let u = l2_dir(
        "l2-unified-tie",
        &[("Unified", "1024K"), ("Unified", "2048K")],
    );
    assert_eq!(l2_cache_bytes(&u.0), Some(2 << 20));
    assert_eq!(walk_cache(&u.0).l2_bytes, Some(2 << 20));
    let d = l2_dir("l2-data-tie", &[("Data", "256K"), ("Data", "512K")]);
    assert_eq!(l2_cache_bytes(&d.0), Some(512 << 10));
    assert_eq!(walk_cache(&d.0).l2_bytes, Some(512 << 10));
}

#[test]
fn cache_sizes_parse_the_sysfs_units() {
    assert_eq!(parse_cache_size("32768K"), Some(32 << 20));
    assert_eq!(parse_cache_size("36M\n"), Some(36 << 20));
    assert_eq!(parse_cache_size("512"), Some(512));
    assert_eq!(parse_cache_size("1G"), Some(1 << 30));
    assert_eq!(parse_cache_size("0K"), None);
    assert_eq!(parse_cache_size("K"), None);
    assert_eq!(parse_cache_size("3T"), 3usize.checked_shl(40));
    assert_eq!(parse_cache_size("3P"), None);
}

#[test]
fn with_l2_bytes_checks_its_entries() {
    let c = CoreId::new;
    let t = Topology::from_cpu_sets(
        &[&[c(0), c(1)]],
        &[&[c(0), c(1)]],
        &[&[c(0), c(1)]],
        &[&[c(0)], &[c(1)]],
        &[],
    )
    .unwrap();
    assert!(t.clone().with_l2_bytes(&[(c(0), 0)]).is_err());
    assert!(t.clone().with_l2_bytes(&[(c(5), 1)]).is_err());
    assert!(t.clone().with_l2_bytes(&[(c(0), 1), (c(0), 2)]).is_err());
    let t = t.with_l2_bytes(&[(c(1), 7)]).unwrap();
    assert_eq!((t.l2_bytes(c(0)), t.l2_bytes(c(1))), (None, Some(7)));
}

#[test]
fn from_sysfs_falls_back_to_thread_siblings_and_collapses_a_missing_cache() {
    let tree = fake_sysfs("fallback", false, false);
    let t = Topology::from_sysfs(&tree.0).unwrap();
    assert_eq!(caches(&t), vec![(0, r(0, 3)), (1, r(4, 7))]);
    assert_eq!(
        sets(t.cores()),
        vec![vec![0, 2], vec![1, 3], vec![4, 6], vec![5, 7]]
    );
}

#[test]
fn from_sysfs_of_an_empty_tree_is_an_error() {
    let tree = TempTree::new("empty");
    let err = Topology::from_sysfs(&tree.0).unwrap_err();
    assert!(err.to_string().contains("no CPU under"));
    assert_eq!(Topology::from_sysfs(&tree.0), reference_from_sysfs(&tree.0));
}

#[test]
fn detect_covers_at_least_one_cpu() {
    let t = Topology::detect();
    assert!(!t.cpus().is_empty());
    assert_eq!(
        t.numa_domains()
            .iter()
            .map(|d| d.cpus().len())
            .sum::<usize>(),
        t.cpus().len()
    );
}

fn ids(cpus: &[CoreId]) -> Vec<usize> {
    cpus.iter().map(|c| c.get()).collect()
}

#[test]
fn nodes_list_each_node_in_locality_order_and_node_key_order() {
    let t = xeon_llc_is_node();
    let nodes: Vec<(NodeKey, Vec<usize>)> = t.nodes().map(|(k, c)| (k, ids(c))).collect();
    assert_eq!(nodes.len(), t.node_count());
    assert_eq!(nodes[0].0, NodeKey::from_index(0));
    assert_eq!(nodes[1].0, NodeKey::from_index(1));
    // Hardware threads of one core are adjacent.
    assert_eq!(nodes[0].1, vec![0, 4, 1, 5, 2, 6, 3, 7]);
    assert_eq!(nodes[1].1, vec![8, 12, 9, 13, 10, 14, 11, 15]);
}

#[test]
fn nodes_group_cores_by_cache_domain_under_snc() {
    // One node holds two L3 domains; cores interleave by CPU number.
    let t = Topology::from_sets(
        None,
        Some(vec![(0, r(0, 7))]),
        Some(vec![vec![0, 1, 4, 5], vec![2, 3, 6, 7]]),
        Some(vec![vec![0, 4], vec![1, 5], vec![2, 6], vec![3, 7]]),
    )
    .unwrap();
    let (_, cpus) = t.nodes().next().unwrap();
    assert_eq!(ids(cpus), vec![0, 4, 1, 5, 2, 6, 3, 7]);
    assert_eq!(t.domain_count(), 2);
}

#[test]
fn restricted_computes_every_level_over_the_subset() {
    let t = xeon_llc_is_node();
    // Two cores of socket 1 and one hardware thread of socket 0.
    let sub = t.restricted(&[1, 8, 12, 9]);
    assert_eq!(sub.node_count(), 2);
    assert_eq!(sub.domain_count(), 2);
    assert_eq!(sub.socket_count(), 2);
    let nodes: Vec<Vec<usize>> = sub.nodes().map(|(_, c)| ids(c)).collect();
    assert_eq!(nodes, vec![vec![1], vec![8, 12, 9]]);
    // A subset inside one node leaves one node.
    let one = t.restricted(&[9, 10]);
    assert_eq!(one.node_count(), 1);
    assert_eq!(one.socket_count(), 1);
    assert_eq!(one.numa_domains()[0].node(), 1);
}

#[test]
fn restricted_to_unlisted_cpus_is_one_node() {
    let sub = xeon_llc_is_node().restricted(&[100, 101]);
    assert_eq!(sub.node_count(), 1);
    assert_eq!(ids(sub.nodes().next().unwrap().1), vec![100, 101]);
}

fn cids(v: &[usize]) -> Vec<CoreId> {
    v.iter().map(|&c| CoreId::new(c)).collect()
}

fn refs(v: &[Vec<CoreId>]) -> Vec<&[CoreId]> {
    v.iter().map(Vec::as_slice).collect()
}

/// Two sockets, one node each, two L3 domains per socket, SMT cores
/// `{2k, 2k+1}`, CPUs `0..16`; the nodes are given highest first.
fn synthetic(bytes: &[(CoreId, usize)]) -> Result<Topology, TopologyError> {
    let sockets = [cids(&r(0, 7)), cids(&r(8, 15))];
    let nodes = [cids(&r(8, 15)), cids(&r(0, 7))];
    let caches = [
        cids(&r(0, 3)),
        cids(&r(4, 7)),
        cids(&r(8, 11)),
        cids(&r(12, 15)),
    ];
    let cores: Vec<Vec<CoreId>> = (0..8).map(|k| cids(&[2 * k, 2 * k + 1])).collect();
    Topology::from_cpu_sets(
        &refs(&sockets),
        &refs(&nodes),
        &refs(&caches),
        &refs(&cores),
        bytes,
    )
}

#[test]
fn from_cpu_sets_builds_a_two_node_smt_machine() {
    let t = synthetic(&[(CoreId::new(0), 1 << 25), (CoreId::new(9), 1 << 24)]).unwrap();
    assert_eq!(
        (t.node_count(), t.domain_count(), t.socket_count()),
        (2, 4, 2)
    );
    let nodes: Vec<(NodeKey, Vec<usize>)> = t
        .nodes()
        .map(|(k, cpus)| (k, cpus.iter().map(|c| c.get()).collect()))
        .collect();
    // Ordered by lowest CPU, locality order inside: cache domain, core, thread.
    assert_eq!(
        nodes,
        vec![
            (NodeKey::from_index(0), r(0, 7)),
            (NodeKey::from_index(1), r(8, 15))
        ]
    );
    assert_eq!(t.cache_bytes(CoreId::new(0)), Some(1 << 25));
    assert_eq!(t.cache_bytes(CoreId::new(9)), Some(1 << 24));
    assert_eq!(t.cache_bytes(CoreId::new(1)), None);

    // A pool restricted to one node's CPUs sees one node, two domains, one
    // socket, and keeps that node's cache sizes.
    let sub = t.restricted(&r(8, 15));
    assert_eq!(
        (sub.node_count(), sub.domain_count(), sub.socket_count()),
        (1, 2, 1)
    );
    assert_eq!(sub.cache_bytes(CoreId::new(9)), Some(1 << 24));
    assert_eq!(sub.cache_bytes(CoreId::new(0)), None);
    let sub = t.restricted(&[0, 1, 8, 9]);
    assert_eq!(
        (sub.node_count(), sub.domain_count(), sub.socket_count()),
        (2, 2, 2)
    );
}

#[test]
fn from_cpu_sets_rejects_malformed_input_without_panicking() {
    let a = [cids(&r(0, 3))];
    let b = [cids(&r(0, 1)), cids(&r(1, 3))]; // CPU 1 twice
    let empty_set: [Vec<CoreId>; 1] = [vec![]];
    let big = [cids(&[0, 1, 5000])];
    let one = |sockets: &[Vec<CoreId>], nodes: &[Vec<CoreId>], bytes: &[(CoreId, usize)]| {
        let cores: Vec<Vec<CoreId>> = (0..4).map(|k| cids(&[k])).collect();
        Topology::from_cpu_sets(
            &refs(sockets),
            &refs(nodes),
            &refs(&a),
            &refs(&cores),
            bytes,
        )
    };
    assert!(one(&a, &a, &[]).is_ok());
    assert!(one(&[], &a, &[]).is_err(), "no socket sets");
    assert!(one(&a, &b, &[]).is_err(), "overlap");
    assert!(one(&a, &empty_set, &[]).is_err(), "empty set");
    assert!(one(&a, &big, &[]).is_err(), "id beyond the supported range");
    assert!(
        one(&[cids(&r(0, 2))], &a, &[]).is_err(),
        "socket misses CPU 3"
    );
    assert!(one(&a, &a, &[(CoreId::new(9), 1)]).is_err(), "unlisted CPU");
    assert!(one(&a, &a, &[(CoreId::new(1), 0)]).is_err(), "zero size");
    assert!(
        one(&a, &a, &[(CoreId::new(1), 1), (CoreId::new(1), 2)]).is_err(),
        "repeated size"
    );
    assert!(Topology::from_cpu_sets(&[], &[], &[], &[], &[]).is_err());
}

#[test]
fn homogeneous_topology_collapses_to_one_perf_class() {
    let t = xeon_llc_is_node();
    assert_eq!(t.perf_class_counts(), &[16]);
    let classes: Vec<(PerfClass, Vec<usize>)> = t
        .perf_classes()
        .map(|(cls, cpus)| (cls, ids(cpus)))
        .collect();
    assert_eq!(classes.len(), 1);
    assert_eq!(classes[0].0.rank(), Some(0));
    assert!(!classes[0].0.is_unknown());
    assert!(classes[0].0 < PerfClass::UNKNOWN);
    assert_eq!(classes[0].1, r(0, 15));
    assert_eq!(t.perf_class_of(CoreId::new(0)), classes[0].0);
    assert_eq!(t.perf_class_of(CoreId::new(999)), PerfClass::UNKNOWN);
}

#[test]
fn from_sysfs_reads_intel_hybrid_pmu_lists() {
    let tree = TempTree::new("intel-hybrid");
    tree.write("cpu_core/cpus", "0-3\n");
    tree.write("cpu_atom/cpus", "4-7\n");
    for cpu in 0..8 {
        let dir = format!("system/cpu/cpu{cpu}/topology");
        tree.write(&format!("{dir}/physical_package_id"), "0\n");
        tree.write(&format!("{dir}/core_cpus_list"), &format!("{cpu}\n"));
    }
    let t = Topology::from_sysfs(tree.0.join("system")).unwrap();
    assert_eq!(t.perf_class_counts(), &[4, 4]);
    let classes: Vec<(PerfClass, Vec<usize>)> = t
        .perf_classes()
        .map(|(cls, cpus)| (cls, ids(cpus)))
        .collect();
    assert_eq!(classes.len(), 2);
    assert!(classes[0].0 < classes[1].0);
    assert!(classes[1].0 < PerfClass::UNKNOWN);
    assert_eq!(classes[0].0.rank(), Some(0));
    assert_eq!(classes[1].0.rank(), Some(1));
    assert_eq!(classes[0].1, vec![0, 1, 2, 3]);
    assert_eq!(classes[1].1, vec![4, 5, 6, 7]);
    assert_eq!(t.perf_class_of(CoreId::new(2)), classes[0].0);
    assert_eq!(t.perf_class_of(CoreId::new(6)), classes[1].0);
}

#[test]
fn from_sysfs_reads_cpu_capacity_fastest_first() {
    let tree = fake_sysfs("arm-big-little", true, false);
    // Three-tier big.LITTLE: CPUs 6-7 prime (1024), 4-5 big (768), 0-3 little (512).
    for (cpu, cap) in [
        (0, 512),
        (1, 512),
        (2, 512),
        (3, 512),
        (4, 768),
        (5, 768),
        (6, 1024),
        (7, 1024),
    ] {
        tree.write(&format!("cpu/cpu{cpu}/cpu_capacity"), &format!("{cap}\n"));
    }
    let t = Topology::from_sysfs(&tree.0).unwrap();
    assert_eq!(t.perf_class_counts(), &[2, 2, 4]);
    let classes: Vec<(Option<u8>, Vec<usize>)> = t
        .perf_classes()
        .map(|(cls, cpus)| (cls.rank(), ids(cpus)))
        .collect();
    assert_eq!(
        classes,
        vec![
            (Some(0), vec![6, 7]),
            (Some(1), vec![4, 5]),
            (Some(2), vec![0, 1, 2, 3]),
        ]
    );
}

#[test]
fn partial_or_equal_cpu_capacity_collapses_to_one_class() {
    let tree = fake_sysfs("equal-cap", true, false);
    for cpu in 0..8 {
        tree.write(&format!("cpu/cpu{cpu}/cpu_capacity"), "1024\n");
    }
    let t = Topology::from_sysfs(&tree.0).unwrap();
    assert_eq!(t.perf_class_counts(), &[8]);

    let partial = fake_sysfs("partial-cap", true, false);
    for cpu in 0..4 {
        partial.write(&format!("cpu/cpu{cpu}/cpu_capacity"), "1024\n");
    }
    let t = Topology::from_sysfs(&partial.0).unwrap();
    assert_eq!(t.perf_class_counts(), &[8]);
}

#[test]
fn restricted_updates_perf_classes_and_drops_empty_classes() {
    let t = Topology::from_sets(None, Some(vec![(0, r(0, 7))]), None, None)
        .unwrap()
        .with_perf_classes(vec![r(0, 3), r(4, 7)])
        .unwrap();
    assert_eq!(t.perf_class_counts(), &[4, 4]);

    let mixed = t.restricted(&[0, 2, 5]);
    assert_eq!(mixed.perf_class_counts(), &[2, 1]);
    let classes: Vec<Vec<usize>> = mixed.perf_classes().map(|(_, c)| ids(c)).collect();
    assert_eq!(classes, vec![vec![0, 2], vec![5]]);

    // Restricting to one class leaves a homogeneous 1-class topology.
    let p_only = t.restricted(&[0, 1, 2, 3]);
    assert_eq!(p_only.perf_class_counts(), &[4]);
    let e_only = t.restricted(&[4, 5]);
    assert_eq!(e_only.perf_class_counts(), &[2]);
    assert_eq!(e_only.perf_class_of(CoreId::new(4)).rank(), Some(0));
}

#[test]
fn detect_reports_nonempty_perf_class_counts() {
    let t = Topology::detect();
    assert!(!t.perf_class_counts().is_empty());
    assert!(t.perf_class_counts().iter().all(|&n| n > 0));
    assert!(t.perf_classes().all(|(_, cpus)| !cpus.is_empty()));
    let listed: usize = t.perf_classes().map(|(_, cpus)| cpus.len()).sum();
    if listed > 0 {
        let counts: Vec<usize> = t.perf_classes().map(|(_, cpus)| cpus.len()).collect();
        assert_eq!(counts.as_slice(), t.perf_class_counts());
    }
}

#[test]
fn from_sysfs_matches_the_reference_on_the_9242_tree_and_counts_reads() {
    let tree = tree_9242("9242");
    let root = tree.0.join("system");
    reset_sysfs_stats();
    let new = Topology::from_sysfs(&root).unwrap();
    let after = sysfs_stats();
    reset_sysfs_stats();
    let old = reference_from_sysfs(&root).unwrap();
    let before = sysfs_stats();
    assert_eq!(new, old);
    assert_eq!(before, (2597, 290), "previous implementation");
    assert_eq!(after, (51, 6), "one cache walk per LLC group");
    assert_eq!(new.cpus().len(), 96);
    assert_eq!(new.socket_count(), 2);
    assert_eq!(new.node_count(), 4);
    assert_eq!(new.domain_count(), 4);
    assert_eq!(new.l2_bytes(CoreId::new(0)), Some(1 << 20));
    assert_eq!(new.cache_bytes(CoreId::new(95)), Some(36608 << 10));
}

#[test]
fn from_sysfs_matches_the_reference_on_a_host_with_smt() {
    let tree = fake_sysfs("smt", true, true);
    tree.write("cpu/smt/active", "1\n");
    for cpu in 0..8 {
        tree.write(
            &format!("cpu/cpu{cpu}/topology/core_siblings_list"),
            "0-7\n",
        );
    }
    let t = assert_matches_reference(&tree.0);
    assert_eq!(
        sets(t.cores()),
        vec![vec![0, 2], vec![1, 3], vec![4, 6], vec![5, 7]]
    );
    assert_eq!(t.l2_bytes(CoreId::new(0)), Some(1 << 20));
}

#[test]
fn from_sysfs_matches_the_reference_on_a_hybrid_cpu() {
    let tree = hybrid_tree("hybrid");
    reset_sysfs_stats();
    let new = Topology::from_sysfs(tree.0.join("system")).unwrap();
    assert_eq!(sysfs_stats().1, 10, "cpu, node, and per-CPU cache walks");
    let old = reference_from_sysfs(&tree.0.join("system")).unwrap();
    assert_eq!(new, old);
    let t = new;
    assert_eq!(t.perf_class_counts(), &[4, 4]);
    assert_eq!(t.l2_bytes(CoreId::new(0)), Some(2 << 20));
    assert_eq!(t.l2_bytes(CoreId::new(4)), Some(512 << 10));
    assert_eq!(t.cache_bytes(CoreId::new(7)), Some(16 << 20));
    assert_eq!(t.domain_count(), 1);

    // Incomplete PMU files do not prove a homogeneous L2 layout.
    let partial = hybrid_tree("hybrid-partial-pmu");
    partial.remove("cpu_atom/cpus");
    let t = assert_matches_reference(&partial.0.join("system"));
    assert_eq!(t.l2_bytes(CoreId::new(0)), Some(2 << 20));
    assert_eq!(t.l2_bytes(CoreId::new(4)), Some(512 << 10));

    // Both PMU lists missing still leaves the hybrid device nodes, which do
    // not prove a homogeneous L2 layout either.
    let no_lists = hybrid_tree("hybrid-no-pmu-lists");
    no_lists.remove("cpu_core/cpus");
    no_lists.remove("cpu_atom/cpus");
    let t = assert_matches_reference(&no_lists.0.join("system"));
    assert_eq!(t.l2_bytes(CoreId::new(0)), Some(2 << 20));
    assert_eq!(t.l2_bytes(CoreId::new(4)), Some(512 << 10));

    // Missing L3 size falls back to the private L2 per CPU, not one L2 size
    // for the whole sharing group.
    let no_l3_size = hybrid_tree("hybrid-no-l3-size");
    for cpu in 0..8 {
        no_l3_size.remove(&format!("system/cpu/cpu{cpu}/cache/index3/size"));
    }
    let t = assert_matches_reference(&no_l3_size.0.join("system"));
    assert_eq!(t.cache_bytes(CoreId::new(0)), Some(2 << 20));
    assert_eq!(t.cache_bytes(CoreId::new(4)), Some(512 << 10));

    // The Atom CPUs expose a different cache tree shape than the Core
    // representative (L3 at index0 without a size, Data at index3); each
    // Atom CPU keeps its own fallback size instead of the Core's L3 size.
    let reordered = hybrid_tree("hybrid-reordered-atom");
    for cpu in 4..8 {
        let cache = reordered.0.join(format!("system/cpu/cpu{cpu}/cache"));
        std::fs::rename(cache.join("index0"), cache.join("swap")).unwrap();
        std::fs::rename(cache.join("index3"), cache.join("index0")).unwrap();
        std::fs::rename(cache.join("swap"), cache.join("index3")).unwrap();
        reordered.remove(&format!("system/cpu/cpu{cpu}/cache/index0/size"));
    }
    let t = assert_matches_reference(&reordered.0.join("system"));
    assert_eq!(t.cache_bytes(CoreId::new(0)), Some(16 << 20));
    for cpu in 4..8 {
        assert_eq!(t.cache_bytes(CoreId::new(cpu)), Some(512 << 10));
    }

    // A noncanonical root alias resolves to the same tree, including the
    // PMU sibling files; a nonexistent component before `..` does not.
    let aliased = hybrid_tree("hybrid-root-alias");
    let canonical = aliased.0.join("system");
    let alias = canonical.join("cpu/..");
    assert_eq!(
        Topology::from_sysfs(&alias),
        reference_from_sysfs(&canonical)
    );
    let missing = canonical.join("nonexistent/..");
    assert!(Topology::from_sysfs(&missing)
        .unwrap_err()
        .to_string()
        .contains("no CPU under"));

    // Partial cpu_capacity data cannot establish core kinds: the L2 sizes
    // stay per CPU even without PMU device nodes.
    let partial_capacity = hybrid_tree("hybrid-partial-capacity");
    std::fs::remove_dir_all(partial_capacity.0.join("cpu_core")).unwrap();
    std::fs::remove_dir_all(partial_capacity.0.join("cpu_atom")).unwrap();
    for cpu in 0..7 {
        let capacity = if cpu < 4 { 1024 } else { 512 };
        partial_capacity.write(
            &format!("system/cpu/cpu{cpu}/cpu_capacity"),
            &format!("{capacity}\n"),
        );
    }
    let t = assert_matches_reference(&partial_capacity.0.join("system"));
    assert_eq!(t.l2_bytes(CoreId::new(0)), Some(2 << 20));
    assert_eq!(t.l2_bytes(CoreId::new(4)), Some(512 << 10));
    assert_eq!(t.l2_bytes(CoreId::new(7)), Some(512 << 10));

    // An empty cpu_capacity file on the first CPU is still a capacity signal,
    // even when every later CPU lacks the file.
    let empty_capacity = hybrid_tree("hybrid-empty-capacity");
    std::fs::remove_dir_all(empty_capacity.0.join("cpu_core")).unwrap();
    std::fs::remove_dir_all(empty_capacity.0.join("cpu_atom")).unwrap();
    empty_capacity.write("system/cpu/cpu0/cpu_capacity", "\n");
    let t = assert_matches_reference(&empty_capacity.0.join("system"));
    assert_eq!(t.l2_bytes(CoreId::new(0)), Some(2 << 20));
    assert_eq!(t.l2_bytes(CoreId::new(4)), Some(512 << 10));

    // Complete capacity data that puts different core kinds in one bucket is
    // not a core-kind signal for L2 sizes.
    let same_bucket = hybrid_tree("hybrid-capacity-same-bucket");
    std::fs::remove_dir_all(same_bucket.0.join("cpu_core")).unwrap();
    std::fs::remove_dir_all(same_bucket.0.join("cpu_atom")).unwrap();
    for cpu in 0..8 {
        let capacity = if cpu == 0 || cpu == 4 { 768 } else { 1024 };
        same_bucket.write(
            &format!("system/cpu/cpu{cpu}/cpu_capacity"),
            &format!("{capacity}\n"),
        );
    }
    let t = assert_matches_reference(&same_bucket.0.join("system"));
    assert_eq!(t.l2_bytes(CoreId::new(0)), Some(2 << 20));
    assert_eq!(t.l2_bytes(CoreId::new(4)), Some(512 << 10));
}

#[test]
fn from_sysfs_matches_the_reference_on_a_restricted_container_tree() {
    let tree = TempTree::new("container");
    tree.write("node/node0/cpulist", "4-7\n");
    tree.write("cpu/online", "4-7\n");
    tree.write("cpu/smt/active", "1\n");
    for cpu in 4..8usize {
        let base = 4 + (cpu - 4) / 2 * 2;
        let sibling = base + (cpu - base + 1) % 2;
        let core = format!("{},{}", cpu.min(sibling), cpu.max(sibling));
        let d = format!("cpu/cpu{cpu}");
        tree.write(&format!("{d}/topology/physical_package_id"), "0\n");
        tree.write(&format!("{d}/topology/core_siblings_list"), "4-7\n");
        tree.write(
            &format!("{d}/topology/core_cpus_list"),
            &format!("{core}\n"),
        );
        for (index, level, ty, shared) in [
            (0, 1, "Data", core.clone()),
            (1, 1, "Instruction", core.clone()),
            (2, 2, "Unified", core.clone()),
            (3, 3, "Unified", "4-7".to_string()),
        ] {
            let idx = format!("{d}/cache/index{index}");
            tree.write(&format!("{idx}/level"), &format!("{level}\n"));
            tree.write(&format!("{idx}/type"), &format!("{ty}\n"));
            tree.write(
                &format!("{idx}/size"),
                if level == 3 { "36M\n" } else { "1024K\n" },
            );
            tree.write(&format!("{idx}/shared_cpu_list"), &format!("{shared}\n"));
        }
    }
    let t = assert_matches_reference(&tree.0);
    assert_eq!(t.cpus(), &[4, 5, 6, 7]);
    assert_eq!(t.node_count(), 1);
    assert_eq!(t.domain_count(), 1);
    assert_eq!(t.cores().len(), 2);
}

#[test]
fn from_sysfs_matches_the_reference_with_offline_cpus() {
    let tree = TempTree::new("offline");
    tree.write("node/node0/cpulist", "0-7\n");
    tree.write("cpu/online", "0-5\n");
    tree.write("cpu/smt/active", "0\n");
    for cpu in 0..8usize {
        let d = format!("cpu/cpu{cpu}");
        tree.write(&format!("{d}/topology/physical_package_id"), "0\n");
        tree.write(&format!("{d}/topology/core_siblings_list"), "0-7\n");
        tree.write(&format!("{d}/topology/core_cpus_list"), &format!("{cpu}\n"));
        if cpu < 6 {
            for (index, level, ty, shared) in [
                (0, 1, "Data", cpu.to_string()),
                (1, 1, "Instruction", cpu.to_string()),
                (2, 2, "Unified", cpu.to_string()),
                (3, 3, "Unified", "0-7".to_string()),
            ] {
                let idx = format!("{d}/cache/index{index}");
                tree.write(&format!("{idx}/level"), &format!("{level}\n"));
                tree.write(&format!("{idx}/type"), &format!("{ty}\n"));
                tree.write(
                    &format!("{idx}/size"),
                    if level == 3 { "36M\n" } else { "1024K\n" },
                );
                tree.write(&format!("{idx}/shared_cpu_list"), &format!("{shared}\n"));
            }
        }
    }
    let t = assert_matches_reference(&tree.0);
    assert_eq!(t.cpus(), &[0, 1, 2, 3, 4, 5, 6, 7]);
    // The offline CPUs have no cache directory, so the cache level collapses.
    assert_eq!(t.domain_count(), 1);
    assert_eq!(t.l2_bytes(CoreId::new(0)), Some(1 << 20));
    assert_eq!(t.l2_bytes(CoreId::new(6)), None);
}

#[test]
fn from_sysfs_matches_the_reference_with_missing_files() {
    // Missing top-level LLC size on every CPU: the size falls back to L2 while
    // the sharing list still comes from the top Unified cache.
    let uniform = fake_sysfs("missing-size-all", true, true);
    for cpu in 0..8 {
        uniform.remove(&format!("cpu/cpu{cpu}/cache/index3/size"));
    }
    let t = assert_matches_reference(&uniform.0);
    assert_eq!(t.cache_bytes(CoreId::new(0)), Some(1 << 20));
    assert_eq!(caches(&t), vec![(0, r(0, 3)), (1, r(4, 7))]);

    // One covered CPU missing that file: it is walked on its own.
    let partial = fake_sysfs("missing-size-one", true, true);
    partial.remove("cpu/cpu3/cache/index3/size");
    let t = assert_matches_reference(&partial.0);
    assert_eq!(t.cache_bytes(CoreId::new(3)), Some(1 << 20));
    assert_eq!(t.cache_bytes(CoreId::new(0)), Some(36 << 20));

    // Missing core files on one CPU collapse the core level.
    let no_core = fake_sysfs("missing-core", false, true);
    no_core.remove("cpu/cpu2/topology/thread_siblings_list");
    let t = assert_matches_reference(&no_core.0);
    assert_eq!(t.cores().len(), 8);

    // Missing package id on a CPU covered by core_siblings_list collapses
    // the socket level even when two packages exist.
    let no_pkg = fake_sysfs("missing-pkg", true, true);
    for cpu in 0..8 {
        let (siblings, package) = if cpu < 4 { ("0-3", "0") } else { ("4-7", "1") };
        no_pkg.write(
            &format!("cpu/cpu{cpu}/topology/core_siblings_list"),
            &format!("{siblings}\n"),
        );
        no_pkg.write(
            &format!("cpu/cpu{cpu}/topology/physical_package_id"),
            &format!("{package}\n"),
        );
    }
    no_pkg.remove("cpu/cpu3/topology/physical_package_id");
    let t = assert_matches_reference(&no_pkg.0);
    assert_eq!(t.socket_count(), 1);

    // A covered CPU with an extra higher cache index is walked in full.
    let extra = fake_sysfs("extra-index", true, true);
    let idx = "cpu/cpu3/cache/index4";
    extra.write(&format!("{idx}/level"), "4\n");
    extra.write(&format!("{idx}/type"), "Unified\n");
    extra.write(&format!("{idx}/size"), "64M\n");
    extra.write(&format!("{idx}/shared_cpu_list"), "0-3\n");
    let t = assert_matches_reference(&extra.0);
    assert_eq!(t.cache_bytes(CoreId::new(3)), Some(64 << 20));
    assert_eq!(t.cache_bytes(CoreId::new(0)), Some(36 << 20));

    // A same-class peer whose Data L1 and Unified L2 indices are swapped and
    // whose L2 size file is missing differs in a slot the representative did
    // not read; its shape still differs, so it is walked in full.
    let swapped = fake_sysfs("swapped-index", true, true);
    let cache = swapped.0.join("cpu/cpu3/cache");
    std::fs::rename(cache.join("index0"), cache.join("swap")).unwrap();
    std::fs::rename(cache.join("index2"), cache.join("index0")).unwrap();
    std::fs::rename(cache.join("swap"), cache.join("index2")).unwrap();
    swapped.remove("cpu/cpu3/cache/index0/size");
    let t = assert_matches_reference(&swapped.0);
    assert_eq!(t.l2_bytes(CoreId::new(3)), None);

    // A representative with a missing attribute does not seed reuse, so a
    // peer missing the same numbered file after a swap is still walked.
    let both_missing = fake_sysfs("swapped-missing-both", true, true);
    both_missing.remove("cpu/cpu0/cache/index0/size");
    let cache = both_missing.0.join("cpu/cpu3/cache");
    std::fs::rename(cache.join("index0"), cache.join("swap")).unwrap();
    std::fs::rename(cache.join("index2"), cache.join("index0")).unwrap();
    std::fs::rename(cache.join("swap"), cache.join("index2")).unwrap();
    both_missing.remove("cpu/cpu3/cache/index0/size");
    let t = assert_matches_reference(&both_missing.0);
    assert_eq!(t.l2_bytes(CoreId::new(3)), None);
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let dst = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &dst);
        } else {
            std::fs::copy(entry.path(), &dst).unwrap();
        }
    }
}

#[test]
fn from_sysfs_handles_duplicate_cpu_directory_ids() {
    let tree = fake_sysfs("duplicate-cpu-id", true, true);
    copy_dir(&tree.0.join("cpu/cpu0"), &tree.0.join("cpu/cpu00"));
    // cpu00 also parses as CPU 0 but has a different L3 size; reusing the
    // group cached for cpu0 would skip this second directory's walk.
    tree.write("cpu/cpu00/cache/index3/size", "48M\n");
    let t = assert_matches_reference(&tree.0);
    assert_eq!(t.cpus(), r(0, 7).as_slice());
    let mut sizes: Vec<(usize, usize)> = t.cache_bytes.to_vec();
    sizes.sort_unstable();
    assert!(sizes.contains(&(0, 36 << 20)));
    assert!(sizes.contains(&(0, 48 << 20)));
}

#[cfg(unix)]
#[test]
fn from_sysfs_follows_a_symlinked_root_to_sibling_pmu_dirs() {
    let tree = hybrid_tree("symlink-pmu");
    let canonical = tree.0.join("system");
    let link_dir = TempTree::new("symlink-pmu-link");
    let link = link_dir.0.join("system");
    std::os::unix::fs::symlink(&canonical, &link).unwrap();
    let t = Topology::from_sysfs(&link).unwrap();
    assert_eq!(t, reference_from_sysfs(&canonical).unwrap());
    assert_eq!(t.perf_class_counts(), &[4, 4]);
    assert_eq!(t.l2_bytes(CoreId::new(0)), Some(2 << 20));
    assert_eq!(t.l2_bytes(CoreId::new(4)), Some(512 << 10));
}

#[cfg(any(target_os = "linux", target_vendor = "apple"))]
#[test]
fn from_sysfs_does_not_reuse_an_unreadable_cache_directory() {
    use std::os::unix::fs::PermissionsExt;

    let tree = fake_sysfs("unreadable-cache", true, true);
    let cache = tree.0.join("cpu/cpu3/cache");
    std::fs::set_permissions(&cache, std::fs::Permissions::from_mode(0o000)).unwrap();
    if std::fs::read_dir(&cache).is_ok() {
        // A privileged runner bypasses directory permissions.
        std::fs::set_permissions(&cache, std::fs::Permissions::from_mode(0o755)).unwrap();
        return;
    }
    assert!(!dir_readable(&cache));
    let new = Topology::from_sysfs(&tree.0);
    let old = reference_from_sysfs(&tree.0);
    std::fs::set_permissions(&cache, std::fs::Permissions::from_mode(0o755)).unwrap();
    let t = new.unwrap();
    assert_eq!(t, old.unwrap());
    assert_eq!(t.cache_bytes(CoreId::new(3)), None);
    assert_eq!(t.cache_bytes(CoreId::new(0)), Some(36 << 20));
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn x86_cpuid_enabled_reflects_arch_prctl() {
    const ARCH_SET_CPUID: libc::c_long = 0x1012;
    struct RestoreCpuid;
    impl Drop for RestoreCpuid {
        fn drop(&mut self) {
            // SAFETY: restores CPUID for the calling thread.
            unsafe {
                libc::syscall(libc::SYS_arch_prctl, ARCH_SET_CPUID, 1 as libc::c_ulong);
            }
        }
    }
    if !x86_cpuid_enabled() {
        return;
    }
    let _ = Topology::detect();
    let _ = x86_hybrid_advertised();
    assert!(x86_cpuid_enabled());
    // SAFETY: `arch_prctl(ARCH_SET_CPUID)` only affects the calling thread.
    let rc = unsafe { libc::syscall(libc::SYS_arch_prctl, ARCH_SET_CPUID, 0 as libc::c_ulong) };
    if rc != 0 {
        return;
    }
    let guard = RestoreCpuid;
    let disabled = !x86_cpuid_enabled();
    let _ = Topology::detect();
    assert!(disabled);
    drop(guard);
    assert!(x86_cpuid_enabled());
}
