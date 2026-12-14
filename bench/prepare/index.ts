/**
 * `npm run bench:prepare` — builds every split that can be built without
 * exposing the sealed set, then reports the sealed files by count and hash only.
 *
 * Regenerating is deterministic: the same seed and upstream revision produce
 * the same bytes. An existing sealed set is never overwritten unless
 * `--force-sealed` is passed.
 */

import { prepareCmrc } from "./cmrc.ts";
import { prepareOov } from "./oov.ts";
import { prepareSealed } from "./sealed.ts";

function hasFlag(name: string): boolean {
  return process.argv.includes(name);
}

async function main(): Promise<number> {
  if (hasFlag("--no-alias")) {
    console.log("[dev] Wikidata alias bucket disabled by --no-alias");
  }
  const results = await prepareCmrc({ aliasBucket: !hasFlag("--no-alias") });
  for (const result of results) {
    console.log(
      `[${result.split}] docs=${result.docs} queries=${result.queries} ` +
        `avgDocChars=${result.avgDocChars.toFixed(1)} buckets=${JSON.stringify(result.buckets)}`,
    );
    if (result.aliasNote !== undefined) {
      console.log(`  ${result.aliasNote}`);
    }
  }

  const oov = await prepareOov({ includeGlossary: !hasFlag("--no-alias") });
  console.log(
    `[oov] docs=${oov.docs} queries=${oov.queries} avgDocChars=${oov.avgDocChars.toFixed(1)} buckets=${JSON.stringify(oov.buckets)}`,
  );
  console.log(`  ${oov.glossaryNote}`);

  const sealed = await prepareSealed({ force: hasFlag("--force-sealed") });
  console.log(
    `[sealed] ${sealed.skipped ? "already present (not regenerated)" : "generated"} ` +
      `docs=${sealed.docs} queries=${sealed.queries} buckets=${JSON.stringify(sealed.buckets)}`,
  );
  for (const file of sealed.files) {
    console.log(`  ${file.name}: ${file.lines} lines, sha256 ${file.sha256}`);
  }
  return 0;
}

main().then(
  (code) => process.exit(code),
  (error) => {
    console.error(error instanceof Error ? error.stack : String(error));
    process.exit(1);
  },
);
