"""Offline structural happy path, deliberately fabricated evidence only."""
import verify as v
from test_verify import fixture


def main():
    proofs = [fixture(group, slot)[1] for group in v.ARMS for slot in range(60)]
    manifest = dict(generated_only=True, production_access=False, draft=v.PLAN,
                    fit=v.digest(b"fit"), shards=proofs)
    pin = v.hashed(manifest)
    print(pin)
    packets = (fixture(group,slot)[0] for group in v.ARMS for slot in range(60))
    print(v.verify_campaign(packets,manifest,pin))


if __name__ == "__main__":
    main()
