bcrypt
======

.. image:: https://img.shields.io/pypi/v/bcrypt.svg
    :target: https://pypi.org/project/bcrypt/
    :alt: Latest Version

.. image:: https://github.com/pyca/bcrypt/workflows/CI/badge.svg?branch=main
    :target: https://github.com/pyca/bcrypt/actions?query=workflow%3ACI+branch%3Amain

Acceptable password hashing for your software and your servers (but you should
really use argon2id or scrypt)


Installation
============

To install bcrypt, simply:

.. code:: console

    $ pip install bcrypt

Note that bcrypt should build very easily on Linux provided you have a C
compiler and a Rust compiler (the minimum supported Rust version is 1.85.0).

For Debian and Ubuntu, the following command will ensure that the required dependencies are installed:

.. code:: console

    $ sudo apt-get install build-essential cargo

For Fedora and RHEL-derivatives, the following command will ensure that the required dependencies are installed:

.. code:: console

    $ sudo yum install gcc cargo

For Alpine, the following command will ensure that the required dependencies are installed:

.. code:: console

    $ apk add --update musl-dev gcc cargo


Alternatives
============

While bcrypt remains an acceptable choice for password storage, depending on your specific use case you may also want to consider using scrypt (either via `standard library`_ or `cryptography`_) or argon2id via `argon2_cffi`_.

Changelog
=========

The changelog is maintained in `CHANGELOG.rst <https://github.com/pyca/bcrypt/blob/main/CHANGELOG.rst>`_

Usage
=====

Password Hashing
~~~~~~~~~~~~~~~~

Hashing and then later checking that a password matches the previous hashed
password is very simple:

.. code:: pycon

    >>> import bcrypt
    >>> password = b"super secret password"
    >>> # Hash a password for the first time, with a randomly-generated salt
    >>> hashed = bcrypt.hashpw(password, bcrypt.gensalt())
    >>> # Check that an unhashed password matches one that has previously been
    >>> # hashed
    >>> if bcrypt.checkpw(password, hashed):
    ...     print("It Matches!")
    ... else:
    ...     print("It Does not Match :(")

KDF
~~~

As of 3.0.0 ``bcrypt`` now offers a ``kdf`` function which does ``bcrypt_pbkdf``.
This KDF is used in OpenSSH's newer encrypted private key format.

.. code:: pycon

    >>> import bcrypt
    >>> key = bcrypt.kdf(
    ...     password=b'password',
    ...     salt=b'salt',
    ...     desired_key_bytes=32,
    ...     rounds=100)


Adjustable Work Factor
~~~~~~~~~~~~~~~~~~~~~~
One of bcrypt's features is an adjustable logarithmic work factor. To adjust
the work factor merely pass the desired number of rounds to
``bcrypt.gensalt(rounds=12)`` which defaults to 12):

.. code:: pycon

    >>> import bcrypt
    >>> password = b"super secret password"
    >>> # Hash a password for the first time, with a certain number of rounds
    >>> hashed = bcrypt.hashpw(password, bcrypt.gensalt(14))
    >>> # Check that a unhashed password matches one that has previously been
    >>> #   hashed
    >>> if bcrypt.checkpw(password, hashed):
    ...     print("It Matches!")
    ... else:
    ...     print("It Does not Match :(")


Adjustable Prefix
~~~~~~~~~~~~~~~~~

Another one of bcrypt's features is an adjustable prefix to let you define what
libraries you'll remain compatible with. To adjust this, pass either ``2a`` or
``2b`` (the default) to ``bcrypt.gensalt(prefix=b"2b")`` as a bytes object.

As of 3.0.0 the ``$2y$`` prefix is still supported in ``hashpw`` but deprecated.

Cost Rotation (Lazy Upgrade)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Hardware gets faster over time, so the cost factor used for new hashes
should be reassessed periodically and existing hashes should be moved to the
new cost gradually.  bcrypt ships a small rotation helper built on top of
``checkpw``/``hashpw``:

.. code:: pycon

    >>> import bcrypt
    >>> password = b"super secret password"
    >>> old_hash = bcrypt.hashpw(password, bcrypt.gensalt(8))
    >>> # On login, verify and (if the cost is below the target) get a
    >>> # fresh hash at the target cost back. Persist result.hash when
    >>> # result.upgraded is True.
    >>> result = bcrypt.checkpw_and_upgrade(password, old_hash, target_rounds=12)
    >>> result.valid
    True
    >>> result.upgraded
    True
    >>> result.new_rounds
    12
    >>> bcrypt.checkpw(password, result.hash)
    True
    >>> # The old hash keeps verifying, so nothing breaks during rollout.
    >>> bcrypt.checkpw(password, old_hash)
    True

Use ``bcrypt.CostRotationManager`` for an isolated policy and statistics
object, and its ``verify_login`` method as the login entry point.
Statistics (checks, upgrades, per-cost distribution and ``old -> new``
upgrade paths) are available from ``RotationStats.snapshot()`` or the
module-level ``bcrypt.rotation_stats_snapshot()``::

    manager = bcrypt.CostRotationManager(target_rounds=12)
    result = manager.verify_login(password, stored_hash)
    if result.upgraded:
        store_new_hash(result.hash)
    report = manager.stats.snapshot()

The target cost can also be derived from a hardware benchmark instead of a
fixed number: ``bcrypt.evaluate_cost(target_ms=250)`` benchmarks the current
machine and recommends a cost whose hash time is close to the target
latency; a manager created with ``target_rounds=None`` re-evaluates
periodically (``evaluation_interval_seconds``) and upgrades logins to the
fresh recommendation.  Set ``upgrade_step`` to stage the increase one or
more rounds per login for a deliberately gradual rollout; by default a
single login jumps straight to the target cost.  Existing ``$2a$``, ``$2b$``
and ``$2y$`` hashes at any supported cost keep verifying unchanged.

Maximum Password Length
~~~~~~~~~~~~~~~~~~~~~~~

Passing ``hashpw`` a password longer than 72 bytes now raises a ``ValueError``.
Previously the password was silently truncated, following the behavior of the 
original OpenBSD ``bcrypt`` implementation. To work around this, a common approach is to hash a
password with a cryptographic hash (such as ``sha256``) and then base64
encode it to prevent NULL byte problems before hashing the result with
``bcrypt``:

.. code:: pycon

    >>> password = b"an incredibly long password" * 10
    >>> hashed = bcrypt.hashpw(
    ...     base64.b64encode(hashlib.sha256(password).digest()),
    ...     bcrypt.gensalt()
    ... )

Compatibility
-------------

This library should be compatible with py-bcrypt and it will run on Python
3.9+ (including free-threaded builds), and PyPy 3.

Security
--------

``bcrypt`` follows the `same security policy as cryptography`_, if you
identify a vulnerability, we ask you to contact us privately.

.. _`same security policy as cryptography`: https://cryptography.io/en/latest/security.html
.. _`standard library`: https://docs.python.org/3/library/hashlib.html#hashlib.scrypt
.. _`argon2_cffi`: https://argon2-cffi.readthedocs.io
.. _`cryptography`: https://cryptography.io/en/latest/hazmat/primitives/key-derivation-functions/#cryptography.hazmat.primitives.kdf.scrypt.Scrypt
