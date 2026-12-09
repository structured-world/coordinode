// Generate the gRPC API reference from the .proto files.
//
// Parses every proto file under proto/coordinode/ (every package version)
// and writes markdown pages to docs/api/: one page per service, one for the
// types shared across services, and an index page. Run by docs:build.
//
//   node scripts/gen-api-docs.ts [--proto-dir <dir>] [--out-dir <dir>]

import { mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { dirname, join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");

const { values: cli } = parseArgs({
  options: {
    "proto-dir": { type: "string" },
    "out-dir": { type: "string" },
  },
});
const PROTO_DIR = resolve(cli["proto-dir"] ?? join(ROOT, "proto", "coordinode"));
const DOCS_API_DIR = resolve(cli["out-dir"] ?? join(ROOT, "docs", "api"));

const GITHUB_PROTO_BASE = "https://github.com/structured-world/coordinode-proto-ce/blob/main/coordinode";

// Services in their display order.
const SERVICE_ORDER = [
  "CypherService",
  "VectorService",
  "TextService",
  "GraphService",
  "SchemaService",
  "BlobService",
  "HealthService",
  "ClusterService",
];

// Inter-node services: their pages carry a warning banner.
const INTERNAL_SERVICES = new Set(["RaftService"]);

const SERVICE_SLUG: Record<string, string> = {
  CypherService: "cypher",
  VectorService: "vector",
  TextService: "text",
  GraphService: "graph",
  SchemaService: "schema",
  BlobService: "blob",
  HealthService: "health",
  ClusterService: "cluster",
  ChangeStreamService: "change-stream",
  RaftService: "raft",
};

// Messages shared across services, documented on the common-types page.
const COMMON_MESSAGES = new Set([
  "PropertyValue",
  "Vector",
  "PropertyList",
  "PropertyMap",
  "NodeId",
  "EdgeId",
  "HlcTimestamp",
  "Node",
  "Edge",
  "PaginationRequest",
  "PaginationResponse",
]);

// ---------------------------------------------------------------------------
// Data model
// ---------------------------------------------------------------------------

interface EnumValue {
  name: string;
  number: number;
  comment: string;
}

interface ProtoEnum {
  name: string;
  comment: string;
  values: EnumValue[];
}

interface ProtoField {
  name: string;
  typeName: string;
  number: number;
  comment: string;
  repeated: boolean;
  isOneof: boolean;
  oneofGroup: string;
}

interface ProtoMessage {
  name: string;
  comment: string;
  fields: ProtoField[];
  oneofs: Map<string, ProtoField[]>;
  nestedEnums: ProtoEnum[];
}

interface RpcMethod {
  name: string;
  request: string;
  response: string;
  streamingRequest: boolean;
  streamingResponse: boolean;
  comment: string;
  httpMethod: string;
  httpPath: string;
}

interface ProtoService {
  name: string;
  comment: string;
  methods: RpcMethod[];
}

interface ParsedProto {
  services: ProtoService[];
  messages: Map<string, ProtoMessage>;
  enums: Map<string, ProtoEnum>;
}

// ---------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------

const HTTP_METHODS = ["get", "post", "put", "delete", "patch"];
const COMMENT_RE = /^\s*\/\/\s?(.*)/;
const SERVICE_RE = /^\s*service\s+(\w+)\s*\{/;
const RPC_RE = /^\s*rpc\s+(\w+)\s*\((stream\s+)?([\w.]+)\)\s*returns\s*\((stream\s+)?([\w.]+)\)/;
const MESSAGE_RE = /^\s*message\s+(\w+)\s*\{/;
const ENUM_RE = /^\s*enum\s+(\w+)\s*\{/;
const ONEOF_RE = /^\s*oneof\s+(\w+)\s*\{/;
const FIELD_RE = /^\s*(repeated\s+|optional\s+)?(.+?)\s+(\w+)\s*=\s*(\d+)\s*;/;
const ENUM_VALUE_RE = /^\s*(\w+)\s*=\s*(\d+)\s*;/;
const HTTP_LINE_RE = new RegExp(`^\\s*(${HTTP_METHODS.join("|")})\\s*:\\s*"([^"]+)"`);

/** Group `n` of a match that is known to have matched. */
function group(m: RegExpExecArray, n: number): string {
  return m[n] ?? "";
}

/** The line at `i`; the callers stay within bounds. */
function at(lines: string[], i: number): string {
  return lines[i] ?? "";
}

function count(text: string, ch: string): number {
  let n = 0;
  for (const c of text) if (c === ch) n += 1;
  return n;
}

/** The `//` comment lines right above `start`, line breaks kept. */
function collectComments(lines: string[], start: number): string {
  const comments: string[] = [];
  for (let i = start - 1; i >= 0; i -= 1) {
    const m = COMMENT_RE.exec(at(lines, i));
    if (!m) break;
    comments.push(group(m, 1));
  }
  return comments.reverse().join("\n").trim();
}

/** Index of the line closing the block opened on line `start`. */
function braceEnd(lines: string[], start: number): number {
  let depth = 0;
  for (let i = start; i < lines.length; i += 1) {
    const line = at(lines, i);
    depth += count(line, "{") - count(line, "}");
    if (depth <= 0) return i;
  }
  return lines.length - 1;
}

/** HTTP method and path of the `google.api.http` option in an RPC body. */
function extractHttpAnnotation(lines: string[], rpcBodyStart: number): [string, string] {
  const end = braceEnd(lines, rpcBodyStart);
  for (let i = rpcBodyStart; i <= end; i += 1) {
    const m = HTTP_LINE_RE.exec(at(lines, i));
    if (m) return [group(m, 1).toUpperCase(), group(m, 2)];
  }
  return ["", ""];
}

/** A type name without its package prefix (map key and value included). */
function stripPackage(raw: string): string {
  const typeName = raw.trim();
  if (typeName.startsWith("map<")) {
    const inner = typeName.slice(4, -1);
    const comma = inner.indexOf(",");
    if (comma >= 0) {
      const k = stripPackage(inner.slice(0, comma).trim());
      const v = stripPackage(inner.slice(comma + 1).trim());
      return `map<${k}, ${v}>`;
    }
    return typeName;
  }
  const dot = typeName.lastIndexOf(".");
  return dot >= 0 ? typeName.slice(dot + 1) : typeName;
}

/** Append one comment line to the pending comment of the next item. */
function appendComment(pending: string, line: string, joiner: string): string {
  return pending ? pending + joiner + line : line;
}

function parseEnumBlock(lines: string[], start: number): ProtoEnum {
  const m = ENUM_RE.exec(at(lines, start));
  const result: ProtoEnum = {
    name: m ? group(m, 1) : "Unknown",
    comment: collectComments(lines, start),
    values: [],
  };
  const end = braceEnd(lines, start);
  let pending = "";
  for (let i = start + 1; i < end; i += 1) {
    const line = at(lines, i);
    const cm = COMMENT_RE.exec(line);
    if (cm) {
      // A value's comment may span several lines; keep all of them.
      pending = appendComment(pending, group(cm, 1), " ");
      continue;
    }
    const vm = ENUM_VALUE_RE.exec(line);
    if (vm) {
      result.values.push({ name: group(vm, 1), number: Number(group(vm, 2)), comment: pending });
    }
    pending = "";
  }
  return result;
}

function parseMessageBlock(lines: string[], start: number): ProtoMessage {
  const m = MESSAGE_RE.exec(at(lines, start));
  const msg: ProtoMessage = {
    name: m ? group(m, 1) : "Unknown",
    comment: collectComments(lines, start),
    fields: [],
    oneofs: new Map(),
    nestedEnums: [],
  };
  const end = braceEnd(lines, start);
  let i = start + 1;
  let pending = "";
  let currentOneof: string | null = null;
  let oneofDepth = 0;

  while (i <= end) {
    const line = at(lines, i);
    const trimmed = line.trim();

    if (!trimmed) {
      pending = "";
      i += 1;
      continue;
    }

    const cm = COMMENT_RE.exec(line);
    if (cm) {
      pending = appendComment(pending, group(cm, 1), " ");
      i += 1;
      continue;
    }

    // Closing brace of a oneof or of the message.
    if (trimmed === "}") {
      if (currentOneof !== null && oneofDepth > 0) {
        oneofDepth -= 1;
        if (oneofDepth === 0) currentOneof = null;
      }
      i += 1;
      continue;
    }

    if (ENUM_RE.test(line)) {
      msg.nestedEnums.push(parseEnumBlock(lines, i));
      i = braceEnd(lines, i) + 1;
      pending = "";
      continue;
    }

    // Nested messages are not documented (none in the published protos).
    if (MESSAGE_RE.test(line)) {
      i = braceEnd(lines, i) + 1;
      pending = "";
      continue;
    }

    const om = ONEOF_RE.exec(line);
    if (om) {
      currentOneof = group(om, 1);
      oneofDepth = 1;
      msg.oneofs.set(currentOneof, []);
      i += 1;
      pending = "";
      continue;
    }

    // An opening brace on its own line.
    if (trimmed === "{") {
      if (currentOneof !== null) oneofDepth += 1;
      i += 1;
      continue;
    }

    const fm = FIELD_RE.exec(line);
    if (fm) {
      const modifier = fm[1];
      const field: ProtoField = {
        name: group(fm, 3),
        typeName: stripPackage(group(fm, 2).trim()),
        number: Number(group(fm, 4)),
        comment: pending,
        repeated: modifier !== undefined && modifier.includes("repeated"),
        isOneof: currentOneof !== null,
        oneofGroup: currentOneof ?? "",
      };
      if (currentOneof !== null) msg.oneofs.get(currentOneof)?.push(field);
      else msg.fields.push(field);
    }
    pending = "";
    i += 1;
  }
  return msg;
}

function parseProtoFile(path: string): ParsedProto {
  const lines = readFileSync(path, "utf8").split(/\r\n|\r|\n/);
  if (lines.length > 0 && lines[lines.length - 1] === "") lines.pop();
  const result: ParsedProto = { services: [], messages: new Map(), enums: new Map() };

  let i = 0;
  while (i < lines.length) {
    const line = at(lines, i);

    const sm = SERVICE_RE.exec(line);
    if (sm) {
      const svc: ProtoService = { name: group(sm, 1), comment: collectComments(lines, i), methods: [] };
      const svcEnd = braceEnd(lines, i);
      let j = i + 1;
      let pending = "";
      while (j < svcEnd) {
        const sline = at(lines, j);
        const cm = COMMENT_RE.exec(sline);
        if (cm) {
          pending = appendComment(pending, group(cm, 1), "\n");
          j += 1;
          continue;
        }
        const rm = RPC_RE.exec(sline);
        if (rm) {
          const rpc: RpcMethod = {
            name: group(rm, 1),
            request: stripPackage(group(rm, 3)),
            response: stripPackage(group(rm, 5)),
            streamingRequest: rm[2] !== undefined,
            streamingResponse: rm[4] !== undefined,
            comment: pending,
            httpMethod: "",
            httpPath: "",
          };
          pending = "";
          if (sline.includes("{")) {
            [rpc.httpMethod, rpc.httpPath] = extractHttpAnnotation(lines, j);
            j = braceEnd(lines, j) + 1;
          } else {
            j += 1;
          }
          svc.methods.push(rpc);
          continue;
        }
        const st = sline.trim();
        if (!st || st === "{" || st === "}") pending = "";
        j += 1;
      }
      result.services.push(svc);
      i = svcEnd + 1;
      continue;
    }

    if (MESSAGE_RE.test(line)) {
      const msg = parseMessageBlock(lines, i);
      result.messages.set(msg.name, msg);
      i = braceEnd(lines, i) + 1;
      continue;
    }

    if (ENUM_RE.test(line)) {
      const en = parseEnumBlock(lines, i);
      result.enums.set(en.name, en);
      i = braceEnd(lines, i) + 1;
      continue;
    }

    i += 1;
  }
  return result;
}

// ---------------------------------------------------------------------------
// Markdown helpers
// ---------------------------------------------------------------------------

function fmtType(field: ProtoField): string {
  return field.repeated ? `\`${field.typeName}[]\`` : `\`${field.typeName}\``;
}

/** Escape what breaks a markdown table or VitePress' Vue parsing. */
function escapeMd(text: string): string {
  return text.replaceAll("|", "\\|").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
}

/** A multi-line comment flattened for a table cell or a YAML string. */
function oneLine(text: string): string {
  return text.split(/\s+/).filter((w) => w !== "").join(" ");
}

/** A comment as a markdown block, paragraphs and lists kept. */
function prose(text: string): string {
  return escapeMd(text.trim());
}

function fieldTable(fields: ProtoField[]): string {
  if (fields.length === 0) return "_No fields._\n";
  const rows = ["| Field | Type | Description |", "|-------|------|-------------|"];
  for (const f of fields) {
    const desc = f.comment ? escapeMd(f.comment) : "—";
    rows.push(`| \`${f.name}\` | ${fmtType(f)} | ${desc} |`);
  }
  return rows.join("\n") + "\n";
}

function enumTable(en: ProtoEnum): string {
  const rows = ["| Value | Number | Description |", "|-------|--------|-------------|"];
  for (const v of en.values) {
    const desc = v.comment ? escapeMd(v.comment) : "—";
    rows.push(`| \`${v.name}\` | \`${v.number}\` | ${desc} |`);
  }
  return rows.join("\n") + "\n";
}

function anchor(name: string): string {
  return name.toLowerCase().replaceAll("_", "-");
}

/** Plain fields followed by the fields of every oneof, in declaration order. */
function allFields(msg: ProtoMessage): ProtoField[] {
  const out = [...msg.fields];
  for (const fields of msg.oneofs.values()) out.push(...fields);
  return out;
}

function messageSection(msg: ProtoMessage): string {
  const parts: string[] = [];
  parts.push(`### ${msg.name} {#${anchor(msg.name)}}\n`);
  if (msg.comment) parts.push(`${prose(msg.comment)}\n`);
  for (const ne of msg.nestedEnums) {
    parts.push(`**\`${ne.name}\`** enum:\n`);
    parts.push(enumTable(ne));
  }
  const fields = allFields(msg);
  parts.push(fields.length > 0 ? fieldTable(fields) : "_No fields._\n");
  return parts.join("\n");
}

/** Code-point order, the order the published pages list names in. */
function sortedNames(names: Iterable<string>): string[] {
  return [...names].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
}

// ---------------------------------------------------------------------------
// Pages
// ---------------------------------------------------------------------------

/** Messages a service reaches from its requests and responses, the shared
 * ones excepted. */
function messageNamesForService(svc: ProtoService, messages: Map<string, ProtoMessage>): string[] {
  const seen = new Set<string>();
  const visit = (name: string): void => {
    const msg = messages.get(name);
    if (seen.has(name) || msg === undefined) return;
    seen.add(name);
    for (const f of allFields(msg)) visit(f.typeName);
  };
  for (const m of svc.methods) {
    visit(m.request);
    visit(m.response);
  }
  return [...seen].filter((n) => !COMMON_MESSAGES.has(n));
}

function messageBlock(
  lines: string[],
  label: string,
  typeName: string,
  streaming: boolean,
  messages: Map<string, ProtoMessage>,
): void {
  lines.push(`**${label}:** \`${streaming ? "stream " : ""}${typeName}\`\n`);
  const msg = messages.get(typeName);
  if (msg === undefined) {
    lines.push(`_See [common types](./common-types#${anchor(typeName)})._\n`);
    return;
  }
  const fields = allFields(msg);
  lines.push(fields.length > 0 ? fieldTable(fields) : `_Empty ${label.toLowerCase()} (no fields)._\n`);
}

const CYPHER_PARAMETERS = [
  "## Query Parameters (REST)\n",
  "Named parameters are passed in the `parameters` map. " +
    "Each value is a JSON object with a single key matching the `PropertyValue` proto field name:\n",
  "```json",
  "{",
  '  "query": "MATCH (n:Concept {name: $name}) RETURN n",',
  '  "parameters": {',
  '    "name":            { "stringValue": "machine learning" },',
  '    "limit":           { "intValue": "10" },',
  '    "threshold":       { "floatValue": 0.4 },',
  '    "active":          { "boolValue": true },',
  '    "question_vector": { "vectorValue": { "values": [0.1, 0.2, 0.3] } },',
  '    "tags":            { "listValue": { "values": [{"stringValue": "ml"}, {"stringValue": "ai"}] } }',
  "  }",
  "}",
  "```\n",
  "Available parameter types:\n",
  "| JSON key | Proto field | Example |",
  "|----------|-------------|---------|",
  '| `stringValue` | `string` | `{ "stringValue": "alice" }` |',
  '| `intValue` | `int64` | `{ "intValue": "42" }` |',
  '| `floatValue` | `double` | `{ "floatValue": 0.95 }` |',
  '| `boolValue` | `bool` | `{ "boolValue": true }` |',
  '| `vectorValue` | `Vector` | `{ "vectorValue": { "values": [0.1, 0.2] } }` |',
  '| `listValue` | `PropertyList` | `{ "listValue": { "values": [...] } }` |',
  '| `bytesValue` | `bytes` | `{ "bytesValue": "&lt;base64&gt;" }` |\n',
  "> **Vector parameters:** use `vectorValue`, not `listValue`. " +
    "`vectorValue` maps to the dedicated `Vector` proto type and enables " +
    "vector index pushdown in the query planner.\n",
].join("\n");

function generateServicePage(
  svc: ProtoService,
  messages: Map<string, ProtoMessage>,
  enums: Map<string, ProtoEnum>,
  protoPathHint: string,
): string {
  const lines: string[] = [];

  // Front matter: YAML, only double quotes escaped.
  lines.push("---");
  if (svc.comment) {
    const safe = oneLine(svc.comment).replaceAll('"', '\\"');
    lines.push(`description: "${svc.name} — ${safe}"`);
  }
  lines.push("---\n");

  lines.push(`# ${svc.name}\n`);
  if (svc.comment) lines.push(`${prose(svc.comment)}\n`);
  if (INTERNAL_SERVICES.has(svc.name)) {
    lines.push(
      "::: warning Internal API\n" +
        "This service is used for **inter-node communication only**. " +
        "It is not intended for external clients and may change without notice.\n" +
        ":::\n",
    );
  }
  if (protoPathHint) {
    lines.push(`::: tip Proto source\n[${protoPathHint}](${GITHUB_PROTO_BASE}/${protoPathHint})\n:::\n`);
  }

  const hasHttp = svc.methods.some((m) => m.httpMethod);
  if (hasHttp && !INTERNAL_SERVICES.has(svc.name)) {
    lines.push(
      "::: info Transport\n" +
        "All methods are available via:\n" +
        "- **gRPC** on port **7080** — native high-performance API\n" +
        "- **REST/JSON** on port **7081** — HTTP/JSON transcoding via embedded structured-proxy\n" +
        ":::\n",
    );
  }

  if (svc.name === "CypherService") lines.push(CYPHER_PARAMETERS);

  if (svc.methods.length > 0) {
    lines.push("## Methods\n");
    for (const rpc of svc.methods) {
      lines.push(`### ${rpc.name}\n`);
      if (rpc.comment) lines.push(`${prose(rpc.comment)}\n`);
      if (rpc.httpMethod && rpc.httpPath) {
        lines.push(`**HTTP**: \`${rpc.httpMethod} ${rpc.httpPath}\`\n`);
      } else if (rpc.streamingResponse && !rpc.httpPath) {
        lines.push("**Transport:** Server-streaming gRPC only (no HTTP transcoding)\n");
      }
      messageBlock(lines, "Request", rpc.request, rpc.streamingRequest, messages);
      messageBlock(lines, "Response", rpc.response, rpc.streamingResponse, messages);
    }
  }

  const localMsgs = messageNamesForService(svc, messages);
  if (localMsgs.length > 0) {
    lines.push("## Types\n");
    for (const name of sortedNames(localMsgs)) {
      const msg = messages.get(name);
      if (msg !== undefined) {
        lines.push(messageSection(msg));
        lines.push("");
      }
    }
  }

  // Enums referenced by this service's messages and by its RPC requests and
  // responses (nested enums are rendered inline with their message).
  const referencedEnums = new Set<string>();
  const collectEnums = (name: string): void => {
    const msg = messages.get(name);
    if (msg === undefined) return;
    for (const f of allFields(msg)) if (enums.has(f.typeName)) referencedEnums.add(f.typeName);
  };
  for (const name of localMsgs) collectEnums(name);
  for (const rpc of svc.methods) {
    collectEnums(rpc.request);
    collectEnums(rpc.response);
  }

  if (referencedEnums.size > 0) {
    lines.push("## Enums\n");
    for (const ename of sortedNames(referencedEnums)) {
      const en = enums.get(ename);
      if (en === undefined) continue;
      lines.push(`### ${ename} {#${anchor(ename)}}\n`);
      if (en.comment) lines.push(`${prose(en.comment)}\n`);
      lines.push(enumTable(en));
      lines.push("");
    }
  }

  return lines.join("\n");
}

const PROPERTY_VALUE_JSON_NOTE = `**JSON encoding (REST API)**

\`PropertyValue\` is a \`oneof\` — in JSON, encode it as an object with exactly one key
matching the camelCase proto field name:

\`\`\`json
{ "stringValue": "hello" }
{ "intValue": "42" }
{ "floatValue": 0.95 }
{ "boolValue": true }
{ "bytesValue": "aGVsbG8=" }
{ "vectorValue": { "values": [0.1, 0.2, 0.3] } }
{ "listValue": { "values": [{"stringValue": "a"}, {"stringValue": "b"}] } }
{ "mapValue": { "entries": { "key": {"intValue": "1"} } } }
\`\`\`

> **Vector parameters:** use \`vectorValue\`, not \`listValue\`. \`vectorValue\` maps to the
> dedicated \`Vector\` proto type and enables vector index pushdown in the query planner.
`;

function generateCommonTypesPage(messages: Map<string, ProtoMessage>, enums: Map<string, ProtoEnum>): string {
  const lines: string[] = [];
  lines.push("---");
  lines.push('description: "Common types shared across all CoordiNode gRPC services"');
  lines.push("---\n");
  lines.push("# Common Types\n");
  lines.push(
    "Types shared across multiple services. Each service page links here for shared message definitions.\n",
  );

  lines.push("## Messages\n");
  for (const name of sortedNames(COMMON_MESSAGES)) {
    const msg = messages.get(name);
    if (msg === undefined) continue;
    lines.push(messageSection(msg));
    if (name === "PropertyValue") lines.push(PROPERTY_VALUE_JSON_NOTE);
    lines.push("");
  }

  const commonEnums = sortedNames([...enums.keys()].filter((k) => !messages.has(k)));
  if (commonEnums.length > 0) {
    lines.push("## Enums\n");
    for (const name of commonEnums) {
      // Service enums listed with the common types for reference.
      if (name !== "ServingStatus" && name !== "TraversalDirection") continue;
      const en = enums.get(name);
      if (en === undefined) continue;
      lines.push(`### ${name} {#${anchor(name)}}\n`);
      if (en.comment) lines.push(`${prose(en.comment)}\n`);
      lines.push(enumTable(en));
      lines.push("");
    }
  }

  return lines.join("\n");
}

function generateIndexPage(services: ProtoService[]): string {
  const lines: string[] = [];
  lines.push("---");
  lines.push('description: "CoordiNode API Reference — gRPC and REST"');
  lines.push("---\n");
  lines.push("# API Reference\n");
  lines.push(
    "CoordiNode exposes services via **gRPC on port 7080** and " +
      "**REST/JSON on port 7081** (HTTP/JSON transcoding via embedded structured-proxy). " +
      "Bolt protocol (7082) and WebSocket subscriptions (7083) are planned for a future release.\n",
  );
  lines.push("## Services\n");
  lines.push("| Service | Description | Proto |");
  lines.push("|---------|-------------|-------|");
  for (const svc of services) {
    const slug = SERVICE_SLUG[svc.name] ?? svc.name.toLowerCase();
    const desc = svc.comment ? escapeMd(oneLine(svc.comment)) : "—";
    lines.push(`| [${svc.name}](./${slug}) | ${desc} | — |`);
  }
  lines.push("");
  lines.push("## Common Types\n");
  lines.push("Messages and enums shared across services: [Common Types](./common-types)\n");
  lines.push("## Ports\n");
  lines.push("| Port | Protocol | Status | Purpose |");
  lines.push("|------|----------|--------|---------|");
  lines.push("| 7080 | gRPC (HTTP/2) | **Active** | Native gRPC API, inter-node communication |");
  lines.push("| 7081 | HTTP/1.1 + JSON | **Active** | REST/JSON transcoding via structured-proxy |");
  lines.push("| 7082 | Bolt | Planned | Neo4j wire protocol compatibility |");
  lines.push("| 7083 | WebSocket | Planned | Subscriptions, live queries |");
  lines.push("| 7084 | HTTP | **Active** | Prometheus `/metrics`, `/health`, `/ready` |");
  lines.push("");
  return lines.join("\n");
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

function* protoFiles(dir: string): Generator<string> {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) yield* protoFiles(path);
    else if (entry.isFile() && entry.name.endsWith(".proto")) yield path;
  }
}

/** Path order by components, so `a/x.proto` precedes `a-b/y.proto`. */
function comparePaths(a: string, b: string): number {
  const pa = a.split(sep);
  const pb = b.split(sep);
  for (let i = 0; i < Math.min(pa.length, pb.length); i += 1) {
    const x = pa[i] ?? "";
    const y = pb[i] ?? "";
    if (x !== y) return x < y ? -1 : 1;
  }
  return pa.length - pb.length;
}

function main(): void {
  let files: string[];
  try {
    files = [...protoFiles(PROTO_DIR)];
  } catch {
    console.error(`ERROR: proto dir not found: ${PROTO_DIR}`);
    process.exit(1);
  }
  mkdirSync(DOCS_API_DIR, { recursive: true });

  // Vendored google protos are not CoordiNode API.
  files = files.filter((p) => !p.split(sep).includes("google")).sort(comparePaths);

  const messages = new Map<string, ProtoMessage>();
  const enums = new Map<string, ProtoEnum>();
  const services: ProtoService[] = [];
  const serviceProtoPath = new Map<string, string>();
  for (const file of files) {
    const parsed = parseProtoFile(file);
    for (const [k, v] of parsed.messages) messages.set(k, v);
    for (const [k, v] of parsed.enums) enums.set(k, v);
    const rel = relative(PROTO_DIR, file).split(sep).join("/");
    for (const svc of parsed.services) {
      services.push(svc);
      serviceProtoPath.set(svc.name, rel);
    }
  }

  const byName = new Map(services.map((s) => [s.name, s]));
  const ordered: ProtoService[] = [];
  for (const name of SERVICE_ORDER) {
    const svc = byName.get(name);
    if (svc !== undefined) ordered.push(svc);
  }
  for (const svc of services) if (!SERVICE_ORDER.includes(svc.name)) ordered.push(svc);

  console.log("Generating API reference pages:");
  for (const svc of ordered) {
    const slug = SERVICE_SLUG[svc.name] ?? svc.name.toLowerCase();
    const page = generateServicePage(svc, messages, enums, serviceProtoPath.get(svc.name) ?? "");
    writeFileSync(join(DOCS_API_DIR, `${slug}.md`), page, "utf8");
    console.log(`  wrote docs/api/${slug}.md`);
  }

  writeFileSync(join(DOCS_API_DIR, "common-types.md"), generateCommonTypesPage(messages, enums), "utf8");
  console.log("  wrote docs/api/common-types.md");

  writeFileSync(join(DOCS_API_DIR, "index.md"), generateIndexPage(ordered), "utf8");
  console.log("  wrote docs/api/index.md");

  console.log(`\nDone: ${ordered.length} services, ${messages.size} messages, ${enums.size} enums.`);
}

main();
