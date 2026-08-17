package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag;

import org.jspecify.annotations.NonNull;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.ResponseEntity;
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
		if (request == null) {
			return ResponseEntity.ok(null);
		}
		return ResponseEntity.ok(this.tagService.create(request));
	}
}
