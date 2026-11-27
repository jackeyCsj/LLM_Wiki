import React, { useEffect, useMemo, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  ActionIcon,
  Alert,
  AppShell,
  Badge,
  Box,
  Burger,
  Button,
  Card,
  Center,
  Checkbox,
  Code,
  Divider,
  Drawer,
  Group,
  JsonInput,
  Loader,
  MantineProvider,
  Menu,
  Modal,
  MultiSelect,
  NumberInput,
  Paper,
  Progress,
  ScrollArea,
  SegmentedControl,
  Select,
  SimpleGrid,
  Skeleton,
  Stack,
  Switch,
  Tabs,
  Text,
  TextInput,
  Textarea,
  ThemeIcon,
  Title,
  Tooltip,
  UnstyledButton,
  createTheme,
} from '@mantine/core';
import { useDisclosure } from '@mantine/hooks';
import { Notifications, notifications } from '@mantine/notifications';
import {
  IconAlertCircle,
  IconBinaryTree,
  IconBook2,
  IconBraces,
  IconChevronDown,
  IconChevronRight,
  IconCircleCheck,
  IconCloudUpload,
  IconCodeDots,
  IconDatabase,
  IconDatabaseCog,
  IconDots,
  IconFile,
  IconFileText,
  IconFolder,
  IconFolderOpen,
  IconFolders,
  IconLayoutSidebarLeftCollapse,
  IconLayoutSidebarLeftExpand,
  IconPlus,
  IconRefresh,
  IconRocket,
  IconSearch,
  IconSettings,
  IconSparkles,
  IconTerminal2,
} from '@tabler/icons-react';
import '@mantine/core/styles.css';
import '@mantine/notifications/styles.css';
import './styles.css';

const theme = createTheme({
  primaryColor: 'indigo',
  defaultRadius: 'md',
  fontFamily: 'Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif',
  headings: { fontFamily: 'Inter, ui-sans-serif, system-ui, "Microsoft YaHei", sans-serif', fontWeight: '650' },
  colors: {
    ink: ['#f7f8fa', '#eef0f4', '#d9dde5', '#b9c0ce', '#8c96a8', '#687386', '#4d586b', '#354052', '#222b3a', '#131a25'],
  },
  components: {
    Button: { defaultProps: { radius: 'md' } },
    Paper: { defaultProps: { radius: 'lg' } },
    Card: { defaultProps: { radius: 'lg' } },
  },
});

const LEVEL_META = {
  L0: { color: 'violet', label: 'L0 摘要' },
  L1: { color: 'blue', label: 'L1 概览' },
  L2: { color: 'teal', label: 'L2 正文' },
  SOURCE: { color: 'gray', label: '来源' },
  INDEX: { color: 'orange', label: '索引' },
};

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  let payload;
  try {
    payload = await response.json();
  } catch {
    throw new Error(`服务返回了无法解析的响应（HTTP ${response.status}）`);
  }
  if (!response.ok || payload.ok === false) {
    throw new Error(payload.error || `请求失败（HTTP ${response.status}）`);
  }
  return payload.data;
}

function post(path, body) {
  return api(path, { method: 'POST', body: JSON.stringify(body) });
}

function notifyError(error) {
  notifications.show({
    color: 'red',
    title: '操作未完成',
    message: error instanceof Error ? error.message : String(error),
    icon: <IconAlertCircle size={18} />,
    autoClose: 8000,
  });
}

function notifySuccess(title, message) {
  notifications.show({ color: 'teal', title, message, icon: <IconCircleCheck size={18} /> });
}

function LevelBadge({ level }) {
  const meta = LEVEL_META[level] || LEVEL_META.L2;
  return <Badge size="xs" variant="light" color={meta.color}>{meta.label}</Badge>;
}

function TreeNode({ node, depth = 0, selectedPath, onFile }) {
  const [open, setOpen] = useState(depth < 1);
  const isDirectory = node.kind === 'directory';
  const Icon = isDirectory ? (open ? IconFolderOpen : IconFolder) : IconFileText;
  return (
    <Box>
      <UnstyledButton
        className={`tree-row ${selectedPath === node.path ? 'tree-row-active' : ''}`}
        style={{ paddingLeft: 10 + depth * 17 }}
        onClick={() => isDirectory ? setOpen((value) => !value) : onFile(node)}
      >
        <Box className="tree-chevron">
          {isDirectory ? (open ? <IconChevronDown size={13} /> : <IconChevronRight size={13} />) : null}
        </Box>
        <Icon size={16} stroke={1.6} className={isDirectory ? 'folder-icon' : 'file-icon'} />
        <Text size="sm" truncate className="tree-label">{node.name}</Text>
        {!isDirectory && node.level && <LevelBadge level={node.level} />}
      </UnstyledButton>
      {isDirectory && open && node.children?.map((child) => (
        <TreeNode key={child.path} node={child} depth={depth + 1} selectedPath={selectedPath} onFile={onFile} />
      ))}
    </Box>
  );
}

function WorkspaceItem({ workspace, active, selectedPath, onSelect, onFile }) {
  const [open, setOpen] = useState(active);
  useEffect(() => { if (active) setOpen(true); }, [active]);
  const stale = workspace.status?.vector_index?.stale !== false;
  return (
    <Box className={`workspace-block ${active ? 'workspace-block-active' : ''}`}>
      <UnstyledButton className="workspace-row" onClick={() => { onSelect(workspace.id); setOpen(true); }}>
        <Box className="workspace-mark"><IconBook2 size={17} stroke={1.7} /></Box>
        <Box style={{ minWidth: 0, flex: 1 }}>
          <Text fw={600} size="sm" truncate>{workspace.name}</Text>
          <Text size="xs" c="dimmed">{workspace.status?.wiki_pages || 0} 页面 · {workspace.status?.source_files || 0} 来源</Text>
        </Box>
        <Tooltip label={stale ? '向量索引待更新' : '向量索引正常'}>
          <Box className={`status-dot ${stale ? 'status-dot-warn' : 'status-dot-ok'}`} />
        </Tooltip>
        <ActionIcon variant="subtle" color="gray" size="sm" onClick={(event) => { event.stopPropagation(); setOpen((v) => !v); }}>
          {open ? <IconChevronDown size={14} /> : <IconChevronRight size={14} />}
        </ActionIcon>
      </UnstyledButton>
      {open && (
        <Box className="workspace-tree">
          {workspace.tree?.length ? workspace.tree.map((node) => (
            <TreeNode key={node.path} node={node} selectedPath={selectedPath} onFile={(file) => onFile(workspace.id, file)} />
          )) : <Text size="xs" c="dimmed" px="md" py="xs">暂无文件</Text>}
        </Box>
      )}
    </Box>
  );
}

function StatCard({ label, value, detail, icon: Icon, color = 'indigo' }) {
  return (
    <Paper withBorder p="lg" className="stat-card">
      <Group justify="space-between" align="flex-start">
        <Stack gap={5}>
          <Text size="xs" c="dimmed" tt="uppercase" fw={650} lts={0.5}>{label}</Text>
          <Text size="xl" fw={700}>{value}</Text>
          <Text size="xs" c="dimmed">{detail}</Text>
        </Stack>
        <ThemeIcon variant="light" color={color} size={38} radius="md"><Icon size={19} stroke={1.7} /></ThemeIcon>
      </Group>
    </Paper>
  );
}

function EmptyWorkspace({ onCreate }) {
  return (
    <Center mih={520}>
      <Stack align="center" gap="sm" maw={420} ta="center">
        <ThemeIcon size={58} radius={18} variant="light"><IconFolders size={28} /></ThemeIcon>
        <Title order={3}>创建第一个工作区</Title>
        <Text c="dimmed">所有工作区都会保存在项目的 workspace 目录中，并在左侧自动形成虚拟目录树。</Text>
        <Button mt="sm" leftSection={<IconPlus size={17} />} onClick={onCreate}>创建工作区</Button>
      </Stack>
    </Center>
  );
}

function ResultCards({ results, onOpenFile }) {
  if (!results.length) return <Alert color="gray" title="没有匹配结果">可以尝试扩大层级范围、清空目录限制或换一个查询描述。</Alert>;
  return <Stack gap="sm">{results.map((item, index) => {
    const level = `L${item.level}`;
    const score = Math.max(0, Math.min(100, item.score * 100));
    return (
      <Card key={`${item.path}-${index}-${item.score}`} withBorder padding="lg" className="result-card">
        <Group justify="space-between" align="flex-start" wrap="nowrap">
          <Group gap="sm" align="flex-start" wrap="nowrap" style={{ minWidth: 0 }}>
            <ThemeIcon variant="light" color={LEVEL_META[level]?.color || 'indigo'} size={38} radius="md">
              {item.level === 0 ? <IconSparkles size={19} /> : item.level === 1 ? <IconBinaryTree size={19} /> : <IconFileText size={19} />}
            </ThemeIcon>
            <Box style={{ minWidth: 0 }}>
              <Group gap="xs"><Text fw={650} truncate>{item.title}</Text><LevelBadge level={level} /></Group>
              <Text size="xs" c="dimmed" ff="monospace" truncate mt={3}>{item.path}</Text>
            </Box>
          </Group>
          <Stack gap={3} align="flex-end" miw={88}>
            <Text size="xs" c="dimmed">相关度</Text>
            <Text fw={700} size="sm">{score.toFixed(1)}%</Text>
          </Stack>
        </Group>
        <Progress value={score} color={score > 80 ? 'teal' : score > 65 ? 'indigo' : 'gray'} size={4} mt="md" />
        <Text className="result-preview" size="sm" mt="md">{item.preview}</Text>
        <Group justify="space-between" mt="md">
          <Code className="uri-code">{item.uri}</Code>
          <Button variant="subtle" size="xs" leftSection={<IconFile size={14} />} onClick={() => onOpenFile(item.path)}>查看文件</Button>
        </Group>
      </Card>
    );
  })}</Stack>;
}

function Dashboard({ workspace, onNavigate }) {
  const status = workspace.status || {};
  const vector = status.vector_index || {};
  return (
    <Stack gap="lg">
      <Box>
        <Text size="sm" c="dimmed">当前工作区</Text>
        <Title order={2} mt={4}>{workspace.name}</Title>
      </Box>
      <SimpleGrid cols={{ base: 1, sm: 2, lg: 4 }}>
        <StatCard label="Wiki 页面" value={status.wiki_pages || 0} detail="L2 知识页面" icon={IconFileText} color="indigo" />
        <StatCard label="语义目录" value={status.semantic_directories || 0} detail="具有 L0 / L1 的目录" icon={IconBinaryTree} color="violet" />
        <StatCard label="向量记录" value={vector.record_count || 0} detail={vector.stale === false ? '索引已就绪' : '需要构建或更新'} icon={IconDatabase} color={vector.stale === false ? 'teal' : 'orange'} />
        <StatCard label="待处理变更" value={status.pending_source_changes?.length || 0} detail={`${status.source_files || 0} 个来源文件`} icon={IconRefresh} color="cyan" />
      </SimpleGrid>
      <Paper withBorder p="xl">
        <Group justify="space-between" align="flex-start">
          <Box>
            <Title order={4}>快捷开始</Title>
            <Text size="sm" c="dimmed" mt={5}>从材料入库到语义检索的常用操作。</Text>
          </Box>
          <Badge variant="dot" color={vector.stale === false ? 'teal' : 'orange'}>{vector.stale === false ? '检索就绪' : '索引待更新'}</Badge>
        </Group>
        <SimpleGrid cols={{ base: 1, sm: 3 }} mt="xl">
          <Button variant="light" size="md" leftSection={<IconCloudUpload size={18} />} onClick={() => onNavigate('ingest')}>导入材料</Button>
          <Button variant="light" size="md" leftSection={<IconRocket size={18} />} onClick={() => onNavigate('compile')}>编译 Wiki</Button>
          <Button variant="light" size="md" leftSection={<IconSearch size={18} />} onClick={() => onNavigate('find')}>语义检索</Button>
        </SimpleGrid>
      </Paper>
      {status.last_run && (
        <Paper withBorder p="lg">
          <Group justify="space-between"><Text fw={600}>最近运行</Text><Code>{status.last_run.run_id}</Code></Group>
          {!!status.last_run.warnings?.length && <Alert color="orange" mt="md" title="运行提示">{status.last_run.warnings.join('\n')}</Alert>}
        </Paper>
      )}
    </Stack>
  );
}

function OperationShell({ title, description, icon: Icon, children, result }) {
  return (
    <Stack gap="lg">
      <Group gap="md" align="flex-start">
        <ThemeIcon size={44} radius="md" variant="light"><Icon size={22} stroke={1.7} /></ThemeIcon>
        <Box><Title order={2}>{title}</Title><Text c="dimmed" size="sm" mt={3}>{description}</Text></Box>
      </Group>
      <Paper withBorder p="xl" className="form-panel">{children}</Paper>
      {result && (
        <Paper withBorder p="lg">
          <Group justify="space-between" mb="sm"><Text fw={650}>最近一次操作结果</Text><Badge color="teal" variant="light">成功</Badge></Group>
          <JsonInput value={JSON.stringify(result, null, 2)} readOnly autosize minRows={4} maxRows={14} validationError="" />
        </Paper>
      )}
    </Stack>
  );
}

function App() {
  const [mobileOpened, mobile] = useDisclosure(false);
  const [desktopCollapsed, setDesktopCollapsed] = useState(() => localStorage.getItem('llm-wiki-sidebar-collapsed') === 'true');
  const [navbarWidth, setNavbarWidth] = useState(() => {
    const saved = Number(localStorage.getItem('llm-wiki-sidebar-width'));
    return Number.isFinite(saved) && saved >= 260 && saved <= 520 ? saved : 330;
  });
  const [catalog, setCatalog] = useState({ workspace_root: '', workspaces: [] });
  const [selectedId, setSelectedId] = useState('');
  const [activeTab, setActiveTab] = useState('dashboard');
  const [loadingCatalog, setLoadingCatalog] = useState(true);
  const [busy, setBusy] = useState('');
  const [selectedPath, setSelectedPath] = useState('');
  const [filePreview, setFilePreview] = useState(null);
  const [previewOpened, preview] = useDisclosure(false);
  const [initOpened, initModal] = useDisclosure(false);
  const [newWorkspace, setNewWorkspace] = useState('');
  const [ingestForm, setIngestForm] = useState({ path: '', name: 'default', mode: 'add' });
  const [compileForm, setCompileForm] = useState({ instruction: '', force_full: false, max_source_chars: 120000 });
  const [findForm, setFindForm] = useState({ query: '', under: '', levels: ['0', '1', '2'], limit: 5 });
  const [findResult, setFindResult] = useState(null);
  const [findView, setFindView] = useState('cards');
  const [operationResults, setOperationResults] = useState({});

  const selected = useMemo(() => catalog.workspaces.find((item) => item.id === selectedId), [catalog, selectedId]);
  const workspaceOptions = catalog.workspaces.map((item) => ({ value: item.id, label: item.name }));

  useEffect(() => {
    localStorage.setItem('llm-wiki-sidebar-collapsed', String(desktopCollapsed));
  }, [desktopCollapsed]);

  useEffect(() => {
    localStorage.setItem('llm-wiki-sidebar-width', String(navbarWidth));
  }, [navbarWidth]);

  function startSidebarResize(event) {
    if (desktopCollapsed || event.button !== 0) return;
    event.preventDefault();
    const startX = event.clientX;
    const startWidth = navbarWidth;
    const previousCursor = document.body.style.cursor;
    const previousSelect = document.body.style.userSelect;
    document.body.style.cursor = 'col-resize';
    document.body.style.userSelect = 'none';
    const move = (moveEvent) => {
      setNavbarWidth(Math.min(520, Math.max(260, startWidth + moveEvent.clientX - startX)));
    };
    const stop = () => {
      document.removeEventListener('pointermove', move);
      document.removeEventListener('pointerup', stop);
      document.body.style.cursor = previousCursor;
      document.body.style.userSelect = previousSelect;
    };
    document.addEventListener('pointermove', move);
    document.addEventListener('pointerup', stop, { once: true });
  }

  const directoryOptions = useMemo(() => {
    if (!selected) return [{ value: '', label: '整个工作区' }];
    const values = new Set();
    const walk = (nodes) => nodes?.forEach((node) => {
      if (node.kind === 'directory' && node.path !== 'sources') values.add(node.path);
      walk(node.children);
    });
    walk(selected.tree);
    return [{ value: '', label: '整个工作区' }, ...[...values].sort().map((value) => ({ value, label: value }))];
  }, [selected]);

  async function refreshCatalog(preferredId) {
    setLoadingCatalog(true);
    try {
      const data = await api('/api/workspaces');
      setCatalog(data);
      setSelectedId((current) => {
        const wanted = preferredId || current;
        return data.workspaces.some((item) => item.id === wanted) ? wanted : data.workspaces[0]?.id || '';
      });
    } catch (error) { notifyError(error); }
    finally { setLoadingCatalog(false); }
  }

  useEffect(() => { refreshCatalog(); }, []);

  async function run(name, callback, successTitle, preferredId = selectedId) {
    setBusy(name);
    try {
      const data = await callback();
      setOperationResults((current) => ({ ...current, [name]: data }));
      notifySuccess(successTitle, '工作区目录与状态已刷新');
      await refreshCatalog(preferredId);
      return data;
    } catch (error) { notifyError(error); return null; }
    finally { setBusy(''); }
  }

  async function createWorkspace() {
    const name = newWorkspace.trim();
    const data = await run('init', () => post('/api/init', { name }), '工作区已创建', name);
    if (data) { setNewWorkspace(''); initModal.close(); setActiveTab('dashboard'); }
  }

  async function openFile(workspaceId, file) {
    setSelectedId(workspaceId); setSelectedPath(file.path); setBusy('preview');
    try {
      const data = await api(`/api/file?workspace=${encodeURIComponent(workspaceId)}&path=${encodeURIComponent(file.path)}`);
      setFilePreview(data); preview.open();
    } catch (error) { notifyError(error); }
    finally { setBusy(''); }
  }

  function openResultFile(path) {
    if (selectedId) openFile(selectedId, { path });
  }

  const sidebar = (
    <Stack h="100%" gap={0}>
      <Group justify="space-between" p="md" pb="sm">
        <Box><Text size="xs" c="dimmed" fw={650} tt="uppercase" lts={0.7}>Workspaces</Text><Text size="xs" c="dimmed" mt={3} truncate maw={220}>{catalog.workspace_root}</Text></Box>
        <Group gap={5}>
          <Tooltip label="刷新"><ActionIcon variant="subtle" color="gray" onClick={() => refreshCatalog()} loading={loadingCatalog}><IconRefresh size={17} /></ActionIcon></Tooltip>
          <Tooltip label="创建工作区"><ActionIcon variant="light" onClick={initModal.open}><IconPlus size={17} /></ActionIcon></Tooltip>
        </Group>
      </Group>
      <Divider />
      <ScrollArea flex={1} p="xs">
        {loadingCatalog ? <Stack p="sm"><Skeleton h={54} /><Skeleton h={54} /></Stack> : catalog.workspaces.length ? catalog.workspaces.map((workspace) => (
          <WorkspaceItem key={workspace.id} workspace={workspace} active={workspace.id === selectedId} selectedPath={selectedPath} onSelect={setSelectedId} onFile={openFile} />
        )) : <Stack align="center" p="xl" gap="xs"><IconFolders size={28} color="var(--mantine-color-gray-5)" /><Text size="sm" c="dimmed" ta="center">workspace 目录中还没有可用工作区</Text><Button variant="light" size="xs" onClick={initModal.open}>立即创建</Button></Stack>}
      </ScrollArea>
      <Box p="md"><Paper bg="var(--mantine-color-gray-0)" p="sm"><Group gap="xs"><IconDatabase size={16} color="var(--mantine-color-gray-6)" /><Text size="xs" c="dimmed">SQLite 本地索引 · 无需配置</Text></Group></Paper></Box>
    </Stack>
  );

  return (
    <AppShell header={{ height: 64 }} navbar={{ width: navbarWidth, breakpoint: 'md', collapsed: { mobile: !mobileOpened, desktop: desktopCollapsed } }} padding={0}>
      <AppShell.Header className="topbar">
        <Group h="100%" px={{ base: 'md', md: 'xl' }} justify="space-between">
          <Group gap="sm">
            <Burger opened={mobileOpened} onClick={mobile.toggle} hiddenFrom="md" size="sm" />
            <Tooltip label={desktopCollapsed ? '展开侧栏' : '折叠侧栏'}>
              <ActionIcon
                visibleFrom="md"
                variant="subtle"
                color="gray"
                size="lg"
                aria-label={desktopCollapsed ? '展开侧栏' : '折叠侧栏'}
                onClick={() => setDesktopCollapsed((value) => !value)}
              >
                {desktopCollapsed ? <IconLayoutSidebarLeftExpand size={19} /> : <IconLayoutSidebarLeftCollapse size={19} />}
              </ActionIcon>
            </Tooltip>
            <Box className="brand-icon"><IconSparkles size={19} /></Box>
            <Box><Text fw={700} size="sm">LLM Wiki</Text><Text size="xs" c="dimmed">Knowledge workspace console</Text></Box>
          </Group>
          <Group gap="sm">
            {workspaceOptions.length > 0 && <Select data={workspaceOptions} value={selectedId} onChange={(value) => value && setSelectedId(value)} w={{ base: 170, sm: 230 }} leftSection={<IconBook2 size={16} />} searchable allowDeselect={false} />}
            <Menu position="bottom-end" shadow="md"><Menu.Target><ActionIcon variant="default" size="lg"><IconDots size={18} /></ActionIcon></Menu.Target><Menu.Dropdown><Menu.Label>工作区工具</Menu.Label><Menu.Item leftSection={<IconRefresh size={15} />} onClick={() => refreshCatalog()}>刷新目录</Menu.Item><Menu.Item leftSection={<IconPlus size={15} />} onClick={initModal.open}>创建工作区</Menu.Item></Menu.Dropdown></Menu>
          </Group>
        </Group>
      </AppShell.Header>
      <AppShell.Navbar className="sidebar">
        {sidebar}
        <Box
          visibleFrom="md"
          className="sidebar-resizer"
          role="separator"
          aria-label="调整侧栏宽度"
          aria-orientation="vertical"
          onPointerDown={startSidebarResize}
        >
          <Box className="sidebar-resizer-grip" />
        </Box>
      </AppShell.Navbar>
      <AppShell.Main className="main-shell">
        <Box className="content-wrap">
          {!selected ? <EmptyWorkspace onCreate={initModal.open} /> : (
            <Tabs value={activeTab} onChange={setActiveTab} variant="pills" className="workspace-tabs">
              <ScrollArea type="never" mb="xl"><Tabs.List wrap="nowrap">
                <Tabs.Tab value="dashboard" leftSection={<IconLayoutSidebarLeftCollapse size={16} />}>概览</Tabs.Tab>
                <Tabs.Tab value="ingest" leftSection={<IconCloudUpload size={16} />}>入库</Tabs.Tab>
                <Tabs.Tab value="compile" leftSection={<IconRocket size={16} />}>编译</Tabs.Tab>
                <Tabs.Tab value="find" leftSection={<IconSearch size={16} />}>检索</Tabs.Tab>
                <Tabs.Tab value="tools" leftSection={<IconSettings size={16} />}>工具</Tabs.Tab>
              </Tabs.List></ScrollArea>
              <Tabs.Panel value="dashboard"><Dashboard workspace={selected} onNavigate={setActiveTab} /></Tabs.Panel>
              <Tabs.Panel value="ingest">
                <OperationShell title="文件入库" description={`将本地材料复制到 ${selected.name}/sources，保留原目录层级。`} icon={IconCloudUpload} result={operationResults.ingest}>
                  <Stack gap="md">
                    <TextInput label="材料路径" description="支持绝对路径；相对路径以项目根目录为准" placeholder="例如：D:\materials\cold" value={ingestForm.path} onChange={(e) => setIngestForm({ ...ingestForm, path: e.currentTarget.value })} leftSection={<IconFolder size={16} />} required />
                    <SimpleGrid cols={{ base: 1, sm: 2 }} className="aligned-fields">
                      <TextInput label="来源集名称" description="后续更新应保持名称稳定" value={ingestForm.name} onChange={(e) => setIngestForm({ ...ingestForm, name: e.currentTarget.value })} required />
                      <Select label="导入模式" description="选择新增、覆盖或镜像同步方式" value={ingestForm.mode} onChange={(value) => setIngestForm({ ...ingestForm, mode: value })} allowDeselect={false} data={[{ value: 'add', label: '新增（不覆盖）' }, { value: 'overwrite', label: '覆盖同名文件' }, { value: 'sync', label: '镜像同步并移除缺失文件' }]} />
                    </SimpleGrid>
                    {ingestForm.mode === 'sync' && <Alert color="orange" title="镜像同步">目标来源集中、本次输入不存在的文件会被删除。</Alert>}
                    <Group justify="flex-end"><Button leftSection={<IconCloudUpload size={17} />} loading={busy === 'ingest'} disabled={!ingestForm.path.trim() || !ingestForm.name.trim()} onClick={() => run('ingest', () => post('/api/ingest', { workspace: selectedId, ...ingestForm }), '材料已入库')}>开始入库</Button></Group>
                  </Stack>
                </OperationShell>
              </Tabs.Panel>
              <Tabs.Panel value="compile">
                <OperationShell title="编译 Wiki" description="提取证据、规划页面、检测冲突，并同步生成 L0 / L1 / L2 索引。" icon={IconRocket} result={operationResults.compile}>
                  <Stack gap="md">
                    <Textarea label="本次补充要求" description="可留空；例如指定语言、读者或表达风格" placeholder="使用中文编写，面向非专业读者……" minRows={4} value={compileForm.instruction} onChange={(e) => setCompileForm({ ...compileForm, instruction: e.currentTarget.value })} />
                    <NumberInput label="最大来源字符数" min={1} max={10000000} thousandSeparator="," value={compileForm.max_source_chars} onChange={(value) => setCompileForm({ ...compileForm, max_source_chars: value })} />
                    <Switch label="强制完整重编" description="会重新规划已有知识页面；仅补建 L0/L1 时无需开启" checked={compileForm.force_full} onChange={(e) => setCompileForm({ ...compileForm, force_full: e.currentTarget.checked })} />
                    {compileForm.force_full && <Alert color="orange" title="完整重编已开启">已有页面可能被模型重新组织，请确认确实需要。</Alert>}
                    <Group justify="flex-end"><Button leftSection={<IconRocket size={17} />} loading={busy === 'compile'} onClick={() => run('compile', () => post('/api/compile', { workspace: selectedId, ...compileForm }), '编译完成')}>开始编译</Button></Group>
                  </Stack>
                </OperationShell>
              </Tabs.Panel>
              <Tabs.Panel value="find">
                <Stack gap="lg">
                  <Group gap="md" align="flex-start"><ThemeIcon size={44} radius="md" variant="light"><IconSearch size={22} /></ThemeIcon><Box><Title order={2}>语义检索</Title><Text c="dimmed" size="sm" mt={3}>跨 L0 目录摘要、L1 目录概览与 L2 页面分块查找相关知识。</Text></Box></Group>
                  <Paper withBorder p="xl" className="form-panel">
                    <Stack gap="md">
                      <TextInput label="查询问题" placeholder="例如：风寒感冒的治疗原则" value={findForm.query} onChange={(e) => setFindForm({ ...findForm, query: e.currentTarget.value })} leftSection={<IconSearch size={16} />} required onKeyDown={(e) => { if (e.key === 'Enter' && findForm.query.trim()) run('find', async () => { const data = await post('/api/find', { workspace: selectedId, ...findForm, levels: findForm.levels.map(Number) }); setFindResult(data); return data; }, '检索完成'); }} />
                      <SimpleGrid cols={{ base: 1, sm: 3 }}>
                        <Select label="目录范围" data={directoryOptions} value={findForm.under} onChange={(value) => setFindForm({ ...findForm, under: value || '' })} searchable allowDeselect={false} />
                        <MultiSelect label="语义层级" data={[{ value: '0', label: 'L0 · 目录摘要' }, { value: '1', label: 'L1 · 目录概览' }, { value: '2', label: 'L2 · 页面正文' }]} value={findForm.levels} onChange={(levels) => setFindForm({ ...findForm, levels })} clearable={false} />
                        <NumberInput label="结果数量" min={1} max={100} value={findForm.limit} onChange={(value) => setFindForm({ ...findForm, limit: value })} />
                      </SimpleGrid>
                      <Group justify="flex-end"><Button leftSection={<IconSearch size={17} />} loading={busy === 'find'} disabled={!findForm.query.trim() || !findForm.levels.length} onClick={() => run('find', async () => { const data = await post('/api/find', { workspace: selectedId, ...findForm, levels: findForm.levels.map(Number) }); setFindResult(data); return data; }, '检索完成')}>开始检索</Button></Group>
                    </Stack>
                  </Paper>
                  {findResult && <Box>
                    <Group justify="space-between" mb="md"><Box><Title order={4}>检索结果</Title><Text size="sm" c="dimmed">“{findResult.query}” · 共 {findResult.count} 条</Text></Box><SegmentedControl size="xs" value={findView} onChange={setFindView} data={[{ value: 'cards', label: '卡片视图' }, { value: 'json', label: 'JSON' }]} /></Group>
                    {findView === 'cards' ? <ResultCards results={findResult.results} onOpenFile={openResultFile} /> : <Paper withBorder p="md"><JsonInput value={JSON.stringify(findResult.results, null, 2)} readOnly autosize minRows={12} maxRows={30} validationError="" /></Paper>}
                  </Box>}
                </Stack>
              </Tabs.Panel>
              <Tabs.Panel value="tools">
                <OperationShell title="索引工具" description="查看索引状态，或在更换 embedding 模型后重建本地 SQLite 向量索引。" icon={IconDatabaseCog} result={operationResults.reindex}>
                  <Stack gap="lg">
                    <Group justify="space-between"><Box><Text fw={650}>向量索引</Text><Text size="sm" c="dimmed">{selected.status.vector_index?.model || '尚未记录 embedding 模型'}</Text></Box><Badge color={selected.status.vector_index?.stale === false ? 'teal' : 'orange'} variant="light">{selected.status.vector_index?.stale === false ? '正常' : '待更新'}</Badge></Group>
                    <Divider />
                    <SimpleGrid cols={{ base: 1, sm: 3 }}><Box><Text size="xs" c="dimmed">记录数</Text><Text fw={650}>{selected.status.vector_index?.record_count || 0}</Text></Box><Box><Text size="xs" c="dimmed">向量维度</Text><Text fw={650}>{selected.status.vector_index?.dimension || '—'}</Text></Box><Box><Text size="xs" c="dimmed">目录数</Text><Text fw={650}>{selected.status.semantic_directories || 0}</Text></Box></SimpleGrid>
                    <Alert color="blue" title="什么时候需要重建？">首次配置 embedding、切换 embedding 模型，或状态显示索引待更新时执行。SQLite 本身无需配置。</Alert>
                    <Group justify="flex-end"><Button variant="light" leftSection={<IconDatabaseCog size={17} />} loading={busy === 'reindex'} onClick={() => run('reindex', () => post('/api/reindex', { workspace: selectedId }), '索引重建完成')}>重建索引</Button></Group>
                  </Stack>
                </OperationShell>
              </Tabs.Panel>
            </Tabs>
          )}
        </Box>
      </AppShell.Main>

      <Modal opened={initOpened} onClose={initModal.close} title={<Group gap="sm"><ThemeIcon variant="light"><IconPlus size={17} /></ThemeIcon><Text fw={650}>创建工作区</Text></Group>} centered>
        <Stack><TextInput label="工作区名称" description="将创建在项目 workspace 目录下" placeholder="例如：medical-wiki" value={newWorkspace} onChange={(e) => setNewWorkspace(e.currentTarget.value)} onKeyDown={(e) => { if (e.key === 'Enter' && newWorkspace.trim()) createWorkspace(); }} autoFocus /><Group justify="flex-end"><Button variant="default" onClick={initModal.close}>取消</Button><Button loading={busy === 'init'} disabled={!newWorkspace.trim()} onClick={createWorkspace}>创建</Button></Group></Stack>
      </Modal>

      <Drawer opened={previewOpened} onClose={preview.close} position="right" size="min(760px, 92vw)" title={<Group gap="xs"><IconFileText size={18} /><Text fw={650}>{filePreview?.path || '文件预览'}</Text>{filePreview?.level && <LevelBadge level={filePreview.level} />}</Group>}>
        {busy === 'preview' ? <Center h={240}><Loader /></Center> : <Paper withBorder p="lg"><Text component="pre" className="file-preview">{filePreview?.content}</Text></Paper>}
      </Drawer>
    </AppShell>
  );
}

createRoot(document.getElementById('root')).render(
  <React.StrictMode><MantineProvider theme={theme} defaultColorScheme="light"><Notifications position="top-right" /><App /></MantineProvider></React.StrictMode>
);
