// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

/**
 * @title  DataSharing
 * @notice Records IPFS CID hashes of encoded data artefacts on-chain.
 *         All framework participants can log data hashes for traceability.
 *         Whitelist controlled by PrvMS (TCA).
 */
contract DataSharing {

    address public prvMS;

    mapping(address => bool) public whitelist;

    struct DataRecord {
        string  ipfsCID;
        string  dataType;   // "latent_batch" | "model" | "scaler"
        address uploader;
        uint256 timestamp;
    }

    DataRecord[] public records;

    event DataRecorded(uint256 indexed recordId, string ipfsCID,
                       string dataType, address uploader);
    event Whitelisted(address indexed account);
    event RemovedFromWhitelist(address indexed account);

    modifier onlyPrvMS() {
        require(msg.sender == prvMS, "Only PrvMS");
        _;
    }

    modifier onlyWhitelisted() {
        require(whitelist[msg.sender], "Not whitelisted");
        _;
    }

    constructor() {
        prvMS = msg.sender;
        whitelist[msg.sender] = true;
    }

    function addToWhiteList(address account) public onlyPrvMS {
        whitelist[account] = true;
        emit Whitelisted(account);
    }

    function deleteFromWhiteList(address account) public onlyPrvMS {
        whitelist[account] = false;
        emit RemovedFromWhitelist(account);
    }

    function recordData(
        string memory ipfsCID,
        string memory dataType
    ) public onlyWhitelisted returns (uint256) {
        DataRecord memory rec = DataRecord({
            ipfsCID:   ipfsCID,
            dataType:  dataType,
            uploader:  msg.sender,
            timestamp: block.timestamp
        });
        records.push(rec);
        uint256 id = records.length - 1;
        emit DataRecorded(id, ipfsCID, dataType, msg.sender);
        return id;
    }

    function getRecord(uint256 id)
        public view
        returns (string memory, string memory, address, uint256)
    {
        require(id < records.length, "Record not found");
        DataRecord storage r = records[id];
        return (r.ipfsCID, r.dataType, r.uploader, r.timestamp);
    }

    function totalRecords() public view returns (uint256) {
        return records.length;
    }
}
