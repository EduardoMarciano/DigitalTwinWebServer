package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag;

import org.jspecify.annotations.NonNull;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.Pageable;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PatchMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/tags")
public class TagController {

	@Autowired
	private TagService tagService;

	@PostMapping
	public ResponseEntity<@NonNull TagResponse> create(@RequestBody TagRequest request) {
		return ResponseEntity.ok(this.tagService.create(request));
	}

	@GetMapping
	public ResponseEntity<@NonNull Page<@NonNull TagResponse>> findAll(Pageable pageable) {
		return ResponseEntity.ok(this.tagService.findAll(pageable));
	}

	@PatchMapping("/{id}")
	public ResponseEntity<@NonNull TagResponse> update(@PathVariable Long id, @RequestBody TagRequest request) {
		return ResponseEntity.ok(this.tagService.update(id, request));
	}
}
